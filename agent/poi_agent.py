"""
OSM Points of Interest (POI) Agent.

Inspired by OpenEarthAgent's AddPoisLayer_worker.py, adapted for fast,
GPU-free execution with corporate SSL proxy support (truststore),
automatic category extraction, density stats, CSV/PNG/GeoJSON exports,
and Windows/QGIS lock-safe writing.
"""

from pathlib import Path
import json
import re

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import osmnx as ox
import pandas as pd
import requests
from shapely.geometry import Point

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
POI_DIR = OUTPUT_DIR / "POI"
POI_DIR.mkdir(parents=True, exist_ok=True)

# Natural-language keyword -> OSM tag mapping
POI_CATEGORY_TAGS = {
    "hospitals": {"amenity": ["hospital", "clinic"]},
    "schools": {"amenity": ["school", "college", "university"]},
    "pharmacies": {"amenity": "pharmacy"},
    "banks": {"amenity": ["bank", "atm"]},
    "police": {"amenity": "police"},
    "fire_stations": {"amenity": "fire_station"},
    "shelters": {"amenity": ["shelter", "social_facility", "community_centre"]},
    "parks": {"leisure": "park"},
    "airports": {"aeroway": ["aerodrome", "airport"]},
    "railways": {"railway": ["station", "halt"]},
    "restaurants": {"amenity": ["restaurant", "cafe"]},
    "fuel": {"amenity": "fuel"},
}

CATEGORY_ALIASES = {
    "hospital": "hospitals",
    "hospitals": "hospitals",
    "clinic": "hospitals",
    "clinics": "hospitals",
    "healthcare": "hospitals",
    "medical": "hospitals",
    "school": "schools",
    "schools": "schools",
    "college": "schools",
    "university": "schools",
    "education": "schools",
    "pharmacy": "pharmacies",
    "pharmacies": "pharmacies",
    "bank": "banks",
    "banks": "banks",
    "atm": "banks",
    "police": "police",
    "fire station": "fire_stations",
    "fire stations": "fire_stations",
    "shelter": "shelters",
    "shelters": "shelters",
    "park": "parks",
    "parks": "parks",
    "airport": "airports",
    "airports": "airports",
    "railway": "railways",
    "train station": "railways",
    "station": "railways",
    "restaurant": "restaurants",
    "restaurants": "restaurants",
    "cafe": "restaurants",
    "fuel": "fuel",
    "petrol": "fuel",
}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def extract_poi_category(prompt):
    """Detect requested POI category from natural language prompt."""
    text = str(prompt or "").lower()
    for phrase in sorted(CATEGORY_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            return CATEGORY_ALIASES[phrase]
    if re.search(r"\b(pois?|points?\s+of\s+interest|amenities|facilities)\b", text):
        return "hospitals"
    return None


def _inject_ssl():
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass


def _pick_display_name(row):
    for key in ("name:en", "name"):
        if key in row.index and pd.notna(row[key]) and str(row[key]).strip():
            return str(row[key]).strip()
    for key in row.index:
        if str(key).startswith("name:") and pd.notna(row[key]) and str(row[key]).strip():
            return str(row[key]).strip()
    return ""


def _fetch_pois_nominatim(geom_wgs84, cat, tags, limit=50):
    """Fast primary POI engine via OSM Nominatim bounded viewbox (< 2 s)."""
    minx, miny, maxx, maxy = geom_wgs84.bounds
    terms = []
    for vals in tags.values():
        vlist = vals if isinstance(vals, list) else [vals]
        terms.extend([str(v).replace("_", " ") for v in vlist])
    if not terms:
        terms = [cat.rstrip("s")]

    seen_ids = set()
    recs = []
    for q_term in terms[:2]:
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": q_term,
                    "format": "jsonv2",
                    "bounded": 1,
                    "viewbox": f"{minx},{maxy},{maxx},{miny}",
                    "limit": int(limit),
                },
                headers={"User-Agent": "GeoIntegrity-AI-Agent/1.0"},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json():
                oid = item.get("osm_id")
                if oid in seen_ids:
                    continue
                lat, lon = float(item["lat"]), float(item["lon"])
                pt = Point(lon, lat)
                if not geom_wgs84.intersects(pt):
                    continue
                seen_ids.add(oid)
                dname = str(item.get("name") or item.get("display_name", "").split(",")[0]).strip()
                recs.append({
                    "display_name": dname,
                    "category": cat,
                    "amenity": str(item.get("type") or q_term),
                    "osm_id": oid,
                    "geometry": pt,
                })
        except Exception:
            continue
    if not recs:
        return gpd.GeoDataFrame(columns=["display_name", "category", "amenity", "osm_id", "geometry"], crs="EPSG:4326")
    return gpd.GeoDataFrame(recs, crs="EPSG:4326")


def _fetch_pois_overpass_direct(geom_wgs84, tags, timeout=18):
    """Lightweight short-timeout fallback against Overpass API."""
    minx, miny, maxx, maxy = geom_wgs84.bounds
    clauses = []
    for k, vals in tags.items():
        vlist = vals if isinstance(vals, list) else [vals]
        for v in vlist:
            clauses.append(f'node["{k}"="{v}"]({miny},{minx},{maxy},{maxx});')
            clauses.append(f'way["{k}"="{v}"]({miny},{minx},{maxy},{maxx});')
    ql = f"[out:json][timeout:{timeout}];({''.join(clauses)});out center;"
    endpoints = (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    )
    last_err = None
    for url in endpoints:
        try:
            r = requests.post(url, data={"data": ql}, headers={"User-Agent": "GeoIntegrity-AI-Agent/1.0"}, timeout=timeout + 5)
            if r.status_code == 200:
                elems = r.json().get("elements", [])
                recs = []
                for e in elems:
                    lat = e.get("lat") or (e.get("center") or {}).get("lat")
                    lon = e.get("lon") or (e.get("center") or {}).get("lon")
                    if lat is None or lon is None:
                        continue
                    t = e.get("tags") or {}
                    recs.append({
                        "display_name": t.get("name:en") or t.get("name") or "",
                        "amenity": t.get("amenity") or t.get("leisure") or t.get("railway") or t.get("aeroway") or "",
                        "osm_id": e.get("id"),
                        "geometry": Point(float(lon), float(lat)),
                    })
                return gpd.GeoDataFrame(recs, crs="EPSG:4326") if recs else gpd.GeoDataFrame(columns=["display_name", "amenity", "osm_id", "geometry"], crs="EPSG:4326")
            last_err = f"HTTP {r.status_code}"
        except Exception as err:
            last_err = str(err)
    raise RuntimeError(f"Overpass POI query failed: {last_err}")


def _safe_write_geojson(gdf, target_path):
    try:
        gdf.to_file(target_path, driver="GeoJSON")
        return str(target_path)
    except (PermissionError, OSError):
        alt = Path(target_path).with_name(f"{Path(target_path).stem}_latest.geojson")
        gdf.to_file(alt, driver="GeoJSON")
        return str(alt)


def find_pois(aoi_gdf, aoi_name, category="hospitals", max_features=1000, focus_radius_m=5000):
    """
    Fetch real OpenStreetMap POIs inside `aoi_gdf` for `category`.
    For very large AOIs (> 5,000 km2), focuses on a `focus_radius_m` buffer around the
    centroid to avoid Overpass timeouts.
    """
    _inject_ssl()
    cat = CATEGORY_ALIASES.get(str(category).lower(), str(category).lower())
    tags = POI_CATEGORY_TAGS.get(cat, {"amenity": cat})

    wgs84 = aoi_gdf.to_crs("EPSG:4326") if aoi_gdf.crs is not None else aoi_gdf.set_crs("EPSG:4326")
    geom_wgs84 = wgs84.geometry.union_all()
    try:
        proj_crs = wgs84.estimate_utm_crs()
        area_km2 = float(wgs84.to_crs(proj_crs).geometry.area.sum() / 1e6)
    except Exception:
        proj_crs = None
        area_km2 = 0.0

    scope = "full_aoi"
    query_geom = geom_wgs84
    if area_km2 > 5000.0 and proj_crs is not None:
        ctr = gpd.GeoSeries([geom_wgs84.centroid], crs="EPSG:4326").to_crs(proj_crs).buffer(focus_radius_m).to_crs("EPSG:4326").iloc[0]
        query_geom = ctr
        scope = f"centroid_sample_{focus_radius_m}m"
        area_km2 = round(3.14159 * (focus_radius_m / 1000.0) ** 2, 2)

    ox.settings.use_cache = True
    ox.settings.overpass_rate_limit = False
    ox.settings.http_user_agent = "GeoIntegrity-AI-Agent/1.0"
    ox.settings.requests_timeout = 18

    # Primary: fast OSM Nominatim bounded query (< 2 s, reliable behind proxies)
    pois = _fetch_pois_nominatim(query_geom, cat, tags, limit=50)
    engine_used = "OSM-Nominatim"

    # Secondary: Overpass direct (short timeout) if Nominatim returns sparse/empty results
    if pois.empty:
        try:
            engine_used = "Overpass-Direct"
            raw = _fetch_pois_overpass_direct(query_geom, tags, timeout=18)
            if not raw.empty:
                raw = raw[raw.geometry.intersects(query_geom)].copy()
                raw["category"] = cat
                pois = raw[["display_name", "category", "amenity", "osm_id", "geometry"]].reset_index(drop=True)
            else:
                pois = gpd.GeoDataFrame(columns=["display_name", "category", "geometry"], crs="EPSG:4326")
        except Exception:
            pois = gpd.GeoDataFrame(columns=["display_name", "category", "geometry"], crs="EPSG:4326")
            engine_used = "OSM-Nominatim"

    # Prefer named POIs first, keep unnamed if total named is small
    if not pois.empty:
        pois["_has_name"] = pois["display_name"].astype(str).str.strip() != ""
        pois = pois.sort_values("_has_name", ascending=False).drop(columns=["_has_name"])
        if bool((pois["display_name"].astype(str).str.strip() != "").any()):
            pois = pois.drop_duplicates(subset=["display_name", "category"], keep="first")
        pois = pois.head(int(max_features)).copy()
        pois["lat"] = pois.geometry.y.round(6)
        pois["lon"] = pois.geometry.x.round(6)
    named_count = int((pois["display_name"].astype(str).str.strip() != "").sum()) if not pois.empty else 0

    safe_aoi = _safe(aoi_name)
    safe_cat = _safe(cat)
    out_geojson = POI_DIR / f"POIS_{safe_aoi}_{safe_cat}.geojson"
    out_csv = POI_DIR / f"POIS_{safe_aoi}_{safe_cat}.csv"
    out_png = POI_DIR / f"POIS_{safe_aoi}_{safe_cat}.png"
    out_json = POI_DIR / f"POIS_{safe_aoi}_{safe_cat}_REPORT.json"

    saved_geojson = _safe_write_geojson(pois, out_geojson) if not pois.empty else None
    if not pois.empty:
        pois.drop(columns=["geometry"]).to_csv(out_csv, index=False, encoding="utf-8")
    else:
        pd.DataFrame(columns=["display_name", "category", "lat", "lon"]).to_csv(out_csv, index=False, encoding="utf-8")

    # Quicklook map PNG
    fig, ax = plt.subplots(figsize=(9.5, 8.0), facecolor="#0B1120")
    ax.set_facecolor("#0F172A")
    gpd.GeoSeries([query_geom], crs="EPSG:4326").plot(ax=ax, facecolor="#1E293B", edgecolor="#10B981", linewidth=1.6)
    if not pois.empty:
        pois.plot(ax=ax, color="#06B6D4", edgecolor="#0B1120", markersize=36, linewidth=0.5, alpha=0.92, zorder=5)
    ax.set_title(
        f"OSM POIs: {cat.replace('_', ' ').title()} — {aoi_name} ({len(pois):,} found)",
        color="#F8FAFC", fontsize=12, fontweight="bold", pad=12,
    )
    ax.tick_params(colors="#94A3B8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    count = int(len(pois))
    density = round(count / area_km2, 4) if area_km2 > 0 else 0.0
    sample_names = [
        str(n) for n in pois.get("display_name", pd.Series(dtype=str)).tolist() if str(n).strip()
    ][:10]

    outputs = {"quicklook_png": str(out_png), "summary_csv": str(out_csv), "report_json": str(out_json)}
    if saved_geojson:
        outputs["pois_geojson"] = saved_geojson

    rep = {
        "module": "OSM Points of Interest (POI)",
        "engine": engine_used,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "category": cat,
        "tags": tags,
        "scope": scope,
        "area_km2": round(area_km2, 2),
        "poi_count": count,
        "named_count": named_count,
        "density_per_km2": density,
        "sample_names": sample_names,
        "outputs": outputs,
    }
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
