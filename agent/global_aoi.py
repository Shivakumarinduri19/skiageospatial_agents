from pathlib import Path
import json
import re

import geopandas as gpd
import requests
from shapely import force_2d
from shapely.geometry import box, shape


# ==========================================
# GLOBAL AOI RESOLVER
# (Priority: OSM Nominatim -> GEE FAO GAUL)
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = OUTPUT_DIR / "VECTOR" / "global_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "GeoSpatialAIAgent/1.0 (local geospatial research tool)"


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_") or "place"


def _load_cached(query_name):
    cache_path = CACHE_DIR / f"{_slug(query_name)}.geojson"
    meta_path = CACHE_DIR / f"{_slug(query_name)}.meta.json"
    if cache_path.exists() and meta_path.exists():
        try:
            gdf = gpd.read_file(cache_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if len(gdf) > 0:
                meta["cached"] = True
                return gdf, meta
        except Exception:
            pass
    return None, None


def _save_cache(query_name, gdf, meta):
    cache_path = CACHE_DIR / f"{_slug(query_name)}.geojson"
    meta_path = CACHE_DIR / f"{_slug(query_name)}.meta.json"
    gdf.to_crs("EPSG:4326").to_file(cache_path, driver="GeoJSON")
    meta_copy = dict(meta)
    meta_copy["cache_file"] = str(cache_path)
    meta_path.write_text(json.dumps(meta_copy, indent=2), encoding="utf-8")


def search_nominatim_polygon(query_name, timeout=20):
    """
    Fetch real polygon boundary for any global city, county, state, or country
    via OpenStreetMap Nominatim (free, zero API key).
    """
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass

    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": str(query_name).strip(),
        "format": "jsonv2",
        "limit": 5,
        "polygon_geojson": 1,
        "polygon_threshold": 0.002,
    }
    resp = requests.get(
        url,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    items = resp.json()
    if not items:
        return None, None

    # Prefer actual Polygon / MultiPolygon boundaries over bare points
    chosen = None
    for item in items:
        gj = item.get("geojson") or {}
        if gj.get("type") in ("Polygon", "MultiPolygon"):
            chosen = item
            break

    if chosen is not None:
        geom = force_2d(shape(chosen["geojson"]))
        geom_source = "osm_nominatim_polygon"
    else:
        chosen = items[0]
        bb = chosen.get("boundingbox")  # [south, north, west, east]
        if not bb or len(bb) != 4:
            return None, None
        south, north, west, east = map(float, bb)
        # Ensure small non-zero bbox for point-only features
        if abs(north - south) < 0.01:
            south -= 0.05
            north += 0.05
        if abs(east - west) < 0.01:
            west -= 0.05
            east += 0.05
        geom = box(west, south, east, north)
        geom_source = "osm_nominatim_bbox"

    if not geom.is_valid:
        geom = geom.buffer(0)

    display_name = chosen.get("display_name", str(query_name))
    short_name = chosen.get("name") or display_name.split(",")[0].strip()
    country_hint = display_name.split(",")[-1].strip() if "," in display_name else ""
    place_type = chosen.get("type") or chosen.get("category") or "boundary"

    gdf = gpd.GeoDataFrame(
        [{"name": short_name, "display_name": display_name, "source": geom_source}],
        geometry=[geom],
        crs="EPSG:4326",
    )
    meta = {
        "level": place_type,
        "name": short_name.upper(),
        "state": country_hint,
        "display_name": display_name,
        "source": geom_source,
        "match_type": "global_nominatim",
        "cached": False,
    }
    return gdf, meta


def search_fao_gaul_polygon(query_name, level=None):
    """
    Fallback global administrative boundary resolver using Google Earth Engine
    FAO GAUL 2015 datasets (level0=country, level1=admin1/state, level2=district/county).
    """
    from agent import gee_agent

    ee = gee_agent.init_gee()
    q = str(query_name).strip()

    levels = [
        ("level0", "FAO/GAUL/2015/level0", "ADM0_NAME", "country"),
        ("level1", "FAO/GAUL/2015/level1", "ADM1_NAME", "state"),
        ("level2", "FAO/GAUL/2015/level2", "ADM2_NAME", "district"),
    ]
    if level == "country":
        levels = [levels[0]]
    elif level == "state":
        levels = [levels[1], levels[0]]
    elif level == "district":
        levels = [levels[2], levels[1]]

    for _, asset, prop, lvl_label in levels:
        try:
            fc = ee.FeatureCollection(asset).filter(
                ee.Filter.stringContains(prop, q)
            )
            if int(fc.limit(1).size().getInfo()) == 0:
                continue
            feat = ee.Feature(fc.first()).simplify(1000)
            info = feat.getInfo()
            geom_json = info.get("geometry")
            if not geom_json:
                continue
            geom = force_2d(shape(geom_json))
            if not geom.is_valid:
                geom = geom.buffer(0)
            props = info.get("properties", {})
            name = str(props.get(prop) or q).strip()
            country = str(props.get("ADM0_NAME") or "").strip()
            gdf = gpd.GeoDataFrame(
                [{"name": name, "country": country, "source": "gee_fao_gaul"}],
                geometry=[geom],
                crs="EPSG:4326",
            )
            meta = {
                "level": lvl_label,
                "name": name.upper(),
                "state": country,
                "display_name": f"{name}, {country}" if country and country != name else name,
                "source": f"gee_fao_gaul_{lvl_label}",
                "match_type": "global_fao_gaul",
                "cached": False,
            }
            return gdf, meta
        except Exception:
            continue

    return None, None


def resolve_global_aoi(query_name, level=None, use_cache=True):
    """Resolve any global place/boundary using cache -> Nominatim -> FAO GAUL."""
    q = str(query_name or "").strip()
    if len(q) < 2:
        raise ValueError("Enter a global place name (e.g., 'London', 'Tokyo', 'Kenya', 'California').")

    if use_cache:
        c_gdf, c_meta = _load_cached(q)
        if c_gdf is not None:
            return c_gdf, c_meta

    # 1. Try OSM Nominatim (fast, real detailed polygon!)
    try:
        gdf, meta = search_nominatim_polygon(q)
        if gdf is not None:
            _save_cache(q, gdf, meta)
            return gdf, meta
    except Exception:
        pass

    # 2. Fallback: GEE FAO GAUL
    try:
        gdf, meta = search_fao_gaul_polygon(q, level=level)
        if gdf is not None:
            _save_cache(q, gdf, meta)
            return gdf, meta
    except Exception:
        pass

    raise ValueError(
        f"Could not find a global boundary for '{q}' via OpenStreetMap Nominatim or GEE FAO GAUL."
    )


def extract_global_place_from_prompt(prompt):
    """
    Extract an explicit place phrase after prepositions ('of', 'in', 'for', 'over')
    when no local Indian district/state matched, e.g.:
      'ndvi of london' -> 'london'
      'lulc stats of tokyo' -> 'tokyo'
      'rainfall in kenya' -> 'kenya'
      'elevation of nepal' -> 'nepal'
    """
    text = str(prompt or "").strip()
    if not text:
        return None

    # Ignore benchmark-style abstract questions with 'county/zip/census/restaurant'
    low = text.lower()
    if any(k in low for k in ("farthest from", "zip code", "zipcode", "restaurant", "ratio of", "which county", "median income", "population")):
        return None

    # Only trigger global extraction when user asks for one of our spatial analyses
    has_task = bool(
        re.search(
            r"\b(ndvi|ndwi|mndwi|ndbi|ndsi|savi|evi|nbr|msi|lulc|dynamic\s*world|"
            r"land\s*cover|dem|srtm|elevation|slope|terrain|rainfall|chirps|"
            r"temperature|era5|satellite|sentinel|landsat|clip|aoi|spectral)\b",
            low,
        )
    )
    if not has_task:
        return None

    m = re.search(
        r"\b(?:of|od|in|for|over)\s+([a-zA-Z][a-zA-Z\s\-]{2,35}?)(?:\s+(?:and|with|using|from|between|by|via|visually|inspect|map|stats?|state|district|county|city|country)\b|[.,?!]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None

    cand = re.sub(r"\s+", " ", m.group(1)).strip()
    banned = {
        "local", "my", "the", "this", "that", "uploaded", "satellite", "image",
        "data", "tiff", "geotiff", "raster", "vector", "shapefile", "area",
        "scene", "forest", "water", "land", "crop", "crops", "city", "town",
        "band", "bands", "sentinel", "landsat", "liss", "srtm", "chirps", "era5",
        "dynamic world", "road", "roads", "osm", "india", "indian",
        "values", "blanks", "filling", "json", "list", "output", "format",
    }
    if cand.lower() in banned or len(cand) < 3:
        return None
    if any(bw in cand.lower().split() for bw in ("filling", "blanks", "json", "format", "values", "output", "list")):
        return None
    # Reject single generic words
    first_word = cand.lower().split()[0]
    if first_word in ("the", "a", "an", "my", "our", "your", "this", "that", "each", "all", "any", "local"):
        cand = " ".join(cand.split()[1:]).strip()
        if not cand or cand.lower() in banned or len(cand) < 3:
            return None

    return cand
