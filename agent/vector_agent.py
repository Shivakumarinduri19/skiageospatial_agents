from pathlib import Path
import difflib
import json
import re
import tempfile
import zipfile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.mask import mask as rasterio_mask
from shapely import force_2d, make_valid
from shapely.geometry import box, mapping


# ==========================================
# PROJECT PATHS
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent

DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = DATA_DIR / "vectors"
SHAPEFILES_DIR = BASE_DIR / "shapefiles"
OUTPUT_DIR = BASE_DIR / "outputs"
VECTOR_OUT_DIR = OUTPUT_DIR / "VECTOR"

VECTOR_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_OUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_VECTOR_EXTS = (".shp", ".geojson", ".json", ".gpkg", ".kml", ".zip")

_ADMIN_INDEX_CACHE = {}


# ==========================================
# FILE DISCOVERY
# ==========================================

def list_vector_files():
    files = []
    if not VECTOR_DIR.exists():
        return files
    for p in sorted(VECTOR_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_VECTOR_EXTS:
            files.append(p)
    return files


def list_raster_targets():
    """Return available satellite GeoTIFFs suitable for projection check & clipping."""
    candidates = []
    preferred = [
        OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif",
        OUTPUT_DIR / "NDVI" / "LISS3_NDVI.tif",
        OUTPUT_DIR / "PREPROCESSED" / "LISS3_FALSE_COLOUR.tif",
    ]
    for p in preferred:
        if p.exists():
            candidates.append(p)

    for p in sorted(list(DATA_DIR.glob("*.tif")) + list(DATA_DIR.glob("*.tiff"))):
        if p not in candidates:
            candidates.append(p)

    return candidates


def read_vector_file(vector_path):
    vector_path = Path(vector_path)
    if not vector_path.exists():
        raise FileNotFoundError(f"Vector file not found: {vector_path}")

    if vector_path.suffix.lower() == ".zip":
        return gpd.read_file(f"zip://{vector_path}")

    return gpd.read_file(vector_path)


def _fix_geometry(geom):
    if geom is None or geom.is_empty:
        return geom
    try:
        geom = force_2d(geom)
    except Exception:
        pass
    if geom.is_valid:
        return geom
    try:
        return make_valid(geom)
    except Exception:
        return geom.buffer(0)


# ==========================================
# INDIA STATE & DISTRICT SHAPEFILE SUPPORT
# ==========================================

def find_admin_shapefiles():
    """Locate uploaded DISTRICT_BOUNDARY.shp and STATE_BOUNDARY.shp files."""
    found = {"district": None, "state": None}
    search_roots = [SHAPEFILES_DIR, VECTOR_DIR, DATA_DIR]
    for root in search_roots:
        if not root.exists():
            continue
        for shp in sorted(root.rglob("*.shp")):
            upper = shp.stem.upper()
            if found["district"] is None and "DISTRICT_BOUNDARY" in upper:
                found["district"] = shp
            elif found["state"] is None and "STATE_BOUNDARY" in upper:
                found["state"] = shp
    return found


def _norm_name(text):
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def get_admin_index(level="district"):
    """Load cached attribute table for district or state shapefile."""
    shps = find_admin_shapefiles()
    shp_path = shps.get(level)
    if shp_path is None:
        return None, None, None, {}

    cache_key = (level, str(shp_path), shp_path.stat().st_mtime)
    if cache_key in _ADMIN_INDEX_CACHE:
        return _ADMIN_INDEX_CACHE[cache_key]

    df = pyogrio.read_dataframe(shp_path, read_geometry=False)
    name_col = "DISTRICT" if level == "district" else "STATE"
    if name_col not in df.columns:
        # Fallback: first text column
        for c in df.columns:
            if df[c].dtype == object:
                name_col = c
                break

    # Cache fast O(1) normalized lookup dict alongside the DataFrame
    norm_map = {}
    state_ut_col = "STATE_UT" if level == "district" and "STATE_UT" in df.columns else None
    for val, st_val in zip(
        df[name_col].tolist(),
        df[state_ut_col].tolist() if state_ut_col else [None] * len(df),
    ):
        v = str(val).strip() if pd.notna(val) else ""
        nv = _norm_name(v)
        if nv and nv not in norm_map:
            s_out = str(st_val).strip() if (state_ut_col and pd.notna(st_val)) else (v if level == "state" else "")
            norm_map[nv] = (v, s_out)

    result = (shp_path, name_col, df, norm_map)
    _ADMIN_INDEX_CACHE[cache_key] = result
    return result


def list_states_and_districts():
    """Return sorted list of states and {state: [districts]} dict."""
    _, state_col, state_df, _ = get_admin_index("state")
    _, dist_col, dist_df, _ = get_admin_index("district")

    states = []
    if state_df is not None and state_col in state_df.columns:
        states = sorted({
            str(x).strip()
            for x in state_df[state_col].dropna().tolist()
            if str(x).strip()
        })

    districts_by_state = {}
    all_districts = []
    if dist_df is not None and dist_col in dist_df.columns:
        state_ut_col = "STATE_UT" if "STATE_UT" in dist_df.columns else None
        for _, row in dist_df.iterrows():
            dname = str(row[dist_col]).strip() if pd.notna(row[dist_col]) else ""
            if not dname:
                continue
            all_districts.append(dname)
            sname = str(row[state_ut_col]).strip() if (state_ut_col and pd.notna(row[state_ut_col])) else "UNKNOWN"
            districts_by_state.setdefault(sname, set()).add(dname)
        districts_by_state = {k: sorted(v) for k, v in sorted(districts_by_state.items())}
        all_districts = sorted(set(all_districts))

    return states, all_districts, districts_by_state


def find_admin_boundary(query_name, level=None):
    """
    Find a matching Indian district or state boundary by exact, normalized,
    or fuzzy name match (handles minor typos like 'adilabd' -> 'ADILABAD').

    Returns dict: {"level", "name", "state", "shp_path", "name_col", "match_type"} or None.
    """
    q_raw = str(query_name or "").strip()
    q_norm = _norm_name(q_raw)
    if len(q_norm) < 3:
        return None

    levels_to_check = [level] if level in ("district", "state") else ["district", "state"]

    # Pass 1: exact normalized O(1) match
    for lvl in levels_to_check:
        shp_path, name_col, df, norm_map = get_admin_index(lvl)
        if df is None:
            continue
        if q_norm in norm_map:
            matched_name, matched_state = norm_map[q_norm]
            return {
                "level": lvl,
                "name": matched_name,
                "state": matched_state,
                "shp_path": shp_path,
                "name_col": name_col,
                "match_type": "exact",
            }

    # Pass 2: fuzzy match (handles typos like 'adilabd')
    best = None
    best_ratio = 0.0
    for lvl in levels_to_check:
        shp_path, name_col, df, norm_map = get_admin_index(lvl)
        if df is None:
            continue

        matches = difflib.get_close_matches(q_norm, list(norm_map.keys()), n=1, cutoff=0.86)
        if matches:
            ratio = difflib.SequenceMatcher(None, q_norm, matches[0]).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                matched_name, matched_state = norm_map[matches[0]]
                best = {
                    "level": lvl,
                    "name": matched_name,
                    "state": matched_state,
                    "shp_path": shp_path,
                    "name_col": name_col,
                    "match_type": f"fuzzy ({ratio:.2f})",
                }
    return best


def load_admin_polygon(name, level="district", allow_global=True):
    """
    Load an Indian district/state polygon quickly using OGR SQL WHERE filter,
    with automatic global fallback via OSM Nominatim / GEE FAO GAUL.
    """
    match = find_admin_boundary(name, level=level)
    if match is None:
        if allow_global:
            from agent import global_aoi
            return global_aoi.resolve_global_aoi(name, level=level)
        raise ValueError(f"Could not find Indian {level or 'district/state'} matching '{name}'.")

    escaped = match["name"].replace("'", "''")
    where = f"{match['name_col']} = '{escaped}'"
    gdf = pyogrio.read_dataframe(match["shp_path"], where=where)
    if len(gdf) == 0:
        raise ValueError(f"No geometry returned for {match['name']}.")

    gdf["geometry"] = gdf.geometry.apply(_fix_geometry)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    match["source"] = "india_shapefile"
    return gdf, match


def get_overlapping_admin_areas(raster_path, level="district"):
    """Return list of districts or states whose bounds overlap the given raster."""
    shp_path, name_col, _, _ = get_admin_index(level)
    if shp_path is None:
        return []
    info = pyogrio.read_info(shp_path)
    with rasterio.open(raster_path) as src:
        r_poly = gpd.GeoSeries([box(*src.bounds)], crs=src.crs)
    r_in_shp = r_poly.to_crs(info["crs"]).iloc[0]
    hits = pyogrio.read_dataframe(shp_path, bbox=tuple(r_in_shp.bounds), read_geometry=False)
    if len(hits) == 0:
        return []
    names = sorted({
        str(x).strip()
        for x in hits[name_col].dropna().tolist()
        if str(x).strip()
    })
    return names


def extract_aoi_from_prompt(prompt):
    """
    Detect an Indian district or state name inside a natural-language prompt
    such as 'ndvi of adilabad', 'ndvi od adilabd', 'clip nizamabad and do ndvi'.
    Includes non-India & English stopword guards to prevent false positives.
    """
    text = str(prompt or "").strip()
    if not text:
        return None

    low = text.lower()

    # Guard: skip Indian district fuzzy lookup on clearly non-Indian queries
    non_india_markers = (
        "county", "parish", "census area", "zip code", "zipcode", "zcta",
        "united states", "u.s.", "san francisco", "chicago", "new york",
        "california", "texas", "florida", "nebraska", "arizona", "hawaii",
        "rhode island", "australia", "kenya", "europe", "canada", "uk ", "london",
    )
    if any(m in low for m in non_india_markers) and "india" not in low:
        return None

    # Explicit level hint if user wrote 'state' or 'district'
    lvl_hint = None
    if "district" in low:
        lvl_hint = "district"
    elif "state" in low:
        lvl_hint = "state"

    # Strip common command words / stopwords and try n-grams (3, 2, 1 words)
    stopwords = {
        "ndvi", "ndwi", "mndwi", "ndbi", "ndsi", "savi", "evi", "nbr", "msi",
        "lulc", "dem", "srtm", "chirps", "era5", "slope", "elevation", "terrain",
        "rainfall", "rain", "temperature", "temp", "weather", "climate", "flood",
        "of", "od", "for", "in", "on", "the", "and", "do", "run", "at", "by",
        "calculate", "compute", "perform", "generate", "create", "make", "compare",
        "clip", "cling", "aoi", "area", "district", "state", "india", "indian",
        "shapefile", "vector", "analysis", "analyse", "analyze", "show", "report",
        "please", "me", "my", "to", "a", "an", "from", "using", "with", "over",
        "satellite", "data", "image", "tiff", "geotiff", "band", "bands", "map",
        "maps", "check", "projection", "crs", "export", "clipped", "vegetation",
        "index", "indices", "spectral", "crop", "health", "what", "is", "explain",
        "how", "need", "want", "tell", "give", "get", "find", "stats", "stat",
        "dynamic", "world", "visually", "visual", "inspect", "patterns", "quality",
        "assess", "shortest", "path", "route", "road", "network", "osm", "local",
        "water", "stress", "built", "forest", "trees", "crops", "urban", "north",
        "south", "east", "west", "mean", "median", "total", "range", "scale",
        "between", "within", "above", "below", "average", "highest", "lowest",
        "most", "least", "many", "much", "number", "count", "distance", "centroid",
        "point", "points", "buffer", "radius", "city", "town", "village", "place",
        "island", "islands", "central", "northern", "southern", "eastern", "western",
    }

    tokens = re.findall(r"[a-zA-Z]+", low)
    meaningful = [t for t in tokens if t not in stopwords and len(t) >= 4]
    if not meaningful:
        return None

    # 1. Exact check on multi-word & single-word candidates (longest first)
    for n in (3, 2, 1):
        for i in range(len(meaningful) - n + 1):
            cand = " ".join(meaningful[i : i + n])
            hit = find_admin_boundary(cand, level=lvl_hint)
            if hit and hit["match_type"] == "exact":
                return hit

    # 2. Strict fuzzy check (>= 0.86, length >= 6) — handles 'adilabd' -> 'ADILABAD'
    for n in (2, 1):
        for i in range(len(meaningful) - n + 1):
            cand = " ".join(meaningful[i : i + n])
            if len(cand) < 6:
                continue
            hit = find_admin_boundary(cand, level=lvl_hint)
            if hit:
                return hit

    return None


def _safe_write_gdf(gdf, target_path, driver):
    """Write vector file; if locked by QGIS on Windows (WinError 32), reuse existing file safely."""
    try:
        gdf.to_file(target_path, driver=driver)
        return str(target_path)
    except (PermissionError, OSError):
        if target_path.exists() and target_path.stat().st_size > 0:
            return str(target_path)
        alt_path = target_path.with_name(f"{target_path.stem}_latest{target_path.suffix}")
        try:
            gdf.to_file(alt_path, driver=driver)
            return str(alt_path)
        except Exception:
            return None
    except Exception:
        if target_path.exists() and target_path.stat().st_size > 0:
            return str(target_path)
        return None


def export_admin_aoi(gdf, aoi_name, raster_crs=None):
    """Export an extracted district/state AOI polygon as GeoJSON, GPKG, and Shapefile zip."""
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(aoi_name).strip()).strip("_").upper() or "AOI"
    out_gdf = gdf.to_crs(raster_crs) if (raster_crs is not None and gdf.crs is not None) else gdf.copy()
    out_gdf["geometry"] = out_gdf.geometry.apply(_fix_geometry)

    geojson_path = VECTOR_OUT_DIR / f"AOI_{safe_name}.geojson"
    gpkg_path = VECTOR_OUT_DIR / f"AOI_{safe_name}.gpkg"
    zip_path = VECTOR_OUT_DIR / f"AOI_{safe_name}_SHAPEFILE.zip"

    gpkg_out = _safe_write_gdf(out_gdf, gpkg_path, "GPKG")
    geojson_out = _safe_write_gdf(out_gdf.to_crs("EPSG:4326"), geojson_path, "GeoJSON")

    shp_exported = None
    try:
        _export_shapefile_zip(out_gdf, zip_path)
        shp_exported = str(zip_path)
    except Exception:
        shp_exported = str(zip_path) if (zip_path.exists() and zip_path.stat().st_size > 0) else None

    return {
        "geojson": geojson_out,
        "gpkg": gpkg_out,
        "shapefile_zip": shp_exported,
    }


def run_aoi_ndvi(
    aoi_name,
    level=None,
    red_file=None,
    nir_file=None,
    stack_file=None,
    red_band=None,
    nir_band=None,
):
    """
    Extract an Indian district/state AOI from uploaded shapefiles, check CRS & area,
    check spatial overlap with the satellite scene, clip RED/NIR to the AOI polygon,
    and run NDVI strictly inside the clipped AOI.
    """
    from agent import ndvi_analyzer

    print("\n================================")
    print(" AOI CLIP & NDVI ANALYSIS")
    print("================================")

    aoi_gdf, match = load_admin_polygon(aoi_name, level=level)
    resolved_name = match["name"]
    state_label = match["state"]
    print(f"Matched {match['level'].upper()}: {resolved_name} ({state_label}) [{match['match_type']}]")

    ndvi_inputs = ndvi_analyzer.resolve_ndvi_inputs(
        red_file=red_file,
        nir_file=nir_file,
        stack_file=stack_file,
        red_band=red_band,
        nir_band=nir_band,
    )
    ref_raster = ndvi_inputs["red_path"]

    raster_poly, raster_crs, _, _, _, _ = _get_raster_bounds_polygon(ref_raster)
    metric_crs = _get_metric_crs(aoi_gdf, raster_crs=raster_crs)

    area_km2 = None
    area_ha = None
    if metric_crs is not None and aoi_gdf.crs is not None:
        m_gdf = aoi_gdf.to_crs(metric_crs)
        area_m2 = float(m_gdf.geometry.area.sum())
        area_km2 = round(area_m2 / 1_000_000.0, 4)
        area_ha = round(area_m2 / 10_000.0, 2)

    crs_match = bool(aoi_gdf.crs == raster_crs) if (aoi_gdf.crs and raster_crs) else None
    aoi_in_raster_crs = aoi_gdf.to_crs(raster_crs) if not crs_match else aoi_gdf.copy()
    aoi_in_raster_crs["geometry"] = aoi_in_raster_crs.geometry.apply(_fix_geometry)

    # Export extracted AOI boundary
    aoi_exports = export_admin_aoi(aoi_gdf, resolved_name, raster_crs=raster_crs)

    # Save overview map showing AOI vs satellite extent
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", resolved_name).strip("_").upper()
    map_path = VECTOR_OUT_DIR / f"AOI_{safe_name}_MAP.png"

    fig, ax = plt.subplots(figsize=(9, 8))
    gpd.GeoSeries([raster_poly]).boundary.plot(
        ax=ax, color="#1f77b4", linewidth=2.0, linestyle="--"
    )
    gpd.GeoSeries([raster_poly]).plot(ax=ax, color="#1f77b4", alpha=0.10)
    aoi_in_raster_crs.plot(
        ax=ax, color="#e74c3c" if not aoi_in_raster_crs.geometry.union_all().intersects(raster_poly) else "#2ca02c",
        alpha=0.35, edgecolor="#1c2833", linewidth=1.5,
    )
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", lw=2, ls="--", label="Satellite Scene Extent"),
            Patch(
                facecolor="#2ca02c" if aoi_in_raster_crs.geometry.union_all().intersects(raster_poly) else "#e74c3c",
                edgecolor="#1c2833",
                alpha=0.45,
                label=f"{resolved_name} ({match['level'].title()})",
            ),
        ],
        loc="best",
    )
    ax.set_title(
        f"AOI Check: {resolved_name} ({state_label}) vs {ref_raster.name}\n"
        f"CRS: {raster_crs}",
        fontsize=12,
        pad=10,
    )
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.savefig(map_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    union_geom = aoi_in_raster_crs.geometry.union_all()
    inter_geom = union_geom.intersection(raster_poly)
    overlaps = bool(not inter_geom.is_empty)
    overlap_pct = (
        round((inter_geom.area / union_geom.area) * 100.0, 2)
        if overlaps and union_geom.area > 0
        else 0.0
    )

    overlapping_districts = get_overlapping_admin_areas(ref_raster, level="district")
    overlapping_states = get_overlapping_admin_areas(ref_raster, level="state")

    aoi_wgs84_bounds = [round(float(x), 4) for x in aoi_gdf.to_crs("EPSG:4326").total_bounds.tolist()]
    raster_wgs84_bounds = [
        round(float(x), 4)
        for x in gpd.GeoSeries([raster_poly], crs=raster_crs).to_crs("EPSG:4326").total_bounds.tolist()
    ]

    aoi_info = {
        "name": resolved_name,
        "level": match["level"],
        "state": state_label,
        "match_type": match["match_type"],
        "source_shapefile": str(match["shp_path"]),
        "vector_crs": str(aoi_gdf.crs),
        "raster_crs": str(raster_crs),
        "crs_match": crs_match,
        "projection_status": "MATCH" if crs_match else "REPROJECTED_TO_RASTER",
        "total_area_km2": area_km2,
        "total_area_ha": area_ha,
        "overlaps_raster": overlaps,
        "overlap_percentage": overlap_pct,
        "aoi_bounds_wgs84": aoi_wgs84_bounds,
        "raster_bounds_wgs84": raster_wgs84_bounds,
        "overview_map": str(map_path),
        "exports": aoi_exports,
    }

    if not overlaps:
        report = {
            "status": "NO_OVERLAP",
            "aoi": aoi_info,
            "ndvi": None,
            "overlapping_districts": overlapping_districts,
            "overlapping_states": overlapping_states,
            "message": (
                f"{resolved_name} ({state_label}) does NOT overlap the currently loaded "
                f"satellite scene ({ref_raster.name}). "
                f"{resolved_name} bounds (WGS84): {aoi_wgs84_bounds}; "
                f"Scene bounds (WGS84): {raster_wgs84_bounds}."
            ),
        }
        report_path = VECTOR_OUT_DIR / f"AOI_{safe_name}_NDVI_REPORT.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)
        return report

    # Overlaps! Clip RED/NIR and run NDVI strictly inside AOI polygon
    ndvi_report = ndvi_analyzer.compute_ndvi_for_aoi(
        aoi_in_raster_crs,
        aoi_name=resolved_name,
        red_file=red_file,
        nir_file=nir_file,
        stack_file=stack_file,
        red_band=red_band,
        nir_band=nir_band,
    )

    report = {
        "status": "SUCCESS",
        "aoi": aoi_info,
        "ndvi": ndvi_report,
        "overlapping_districts": overlapping_districts,
        "overlapping_states": overlapping_states,
        "message": (
            f"Clipped {resolved_name} ({state_label}) AOI ({overlap_pct:.1f}% inside scene) "
            f"and computed NDVI (Mean: {ndvi_report['statistics']['mean']:.4f}, "
            f"Vegetated >= 0.2: {ndvi_report['statistics']['vegetated_percentage']:.1f}%)."
        ),
    }

    report_path = VECTOR_OUT_DIR / f"AOI_{safe_name}_NDVI_REPORT.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report


def _get_metric_crs(gdf, raster_crs=None):
    """Choose a projected CRS for accurate area/perimeter computation."""
    if raster_crs is not None and raster_crs.is_projected:
        return raster_crs
    if gdf.crs is not None and gdf.crs.is_projected:
        return gdf.crs
    if gdf.crs is not None:
        try:
            return gdf.estimate_utm_crs()
        except Exception:
            pass
    return None


def _get_raster_bounds_polygon(raster_path):
    with rasterio.open(raster_path) as src:
        return box(*src.bounds), src.crs, src.bounds, src.width, src.height, src.count


def _export_shapefile_zip(gdf, zip_path):
    """Export GeoDataFrame to a zipped ESRI Shapefile."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_shp = Path(tmpdir) / "CLIPPED_AOI.shp"
        export_gdf = gdf.copy()
        # Shapefile requires <= 10 char column names and no list/dict types
        rename_map = {}
        used = set()
        for col in export_gdf.columns:
            if col == export_gdf.geometry.name:
                continue
            short = str(col)[:10]
            base = short
            i = 1
            while short.lower() in used:
                suffix = str(i)
                short = base[: 10 - len(suffix)] + suffix
                i += 1
            used.add(short.lower())
            rename_map[col] = short
            if export_gdf[col].dtype == object:
                export_gdf[col] = export_gdf[col].astype(str)
        export_gdf = export_gdf.rename(columns=rename_map)
        export_gdf.to_file(tmp_shp, driver="ESRI Shapefile")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in Path(tmpdir).iterdir():
                if item.is_file():
                    zf.write(item, arcname=item.name)


# ==========================================
# VECTOR ANALYSIS (PROJECTION, GEOMETRY, AREA)
# ==========================================

def analyze_vector(vector_path, raster_path=None, fix_invalid=True):
    vector_path = Path(vector_path)
    gdf = read_vector_file(vector_path)

    original_count = len(gdf)
    null_or_empty = int(gdf.geometry.isna().sum() + gdf.geometry.dropna().is_empty.sum())
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()

    if len(gdf) == 0:
        raise ValueError(f"No non-empty geometries found in {vector_path.name}.")

    invalid_before = int((~gdf.geometry.is_valid).sum())
    if fix_invalid and invalid_before > 0:
        gdf["geometry"] = gdf.geometry.apply(_fix_geometry)
        gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    invalid_after = int((~gdf.geometry.is_valid).sum())

    geom_types = sorted(gdf.geometry.geom_type.dropna().unique().tolist())

    vec_crs = gdf.crs
    raster_crs = None
    raster_poly = None
    raster_bounds = None
    crs_match = None
    reprojected_for_raster = False

    if raster_path is not None:
        raster_path = Path(raster_path)
        raster_poly, raster_crs, raster_bounds, r_w, r_h, r_c = (
            _get_raster_bounds_polygon(raster_path)
        )
        if vec_crs is not None and raster_crs is not None:
            crs_match = bool(vec_crs == raster_crs)

    metric_crs = _get_metric_crs(gdf, raster_crs=raster_crs)

    # Calculate per-feature area and perimeter in metric CRS when available
    if metric_crs is not None and vec_crs is not None:
        gdf_metric = gdf.to_crs(metric_crs)
        areas_m2 = gdf_metric.geometry.area
        perims_m = gdf_metric.geometry.length
        area_km2_series = areas_m2 / 1_000_000.0
        area_ha_series = areas_m2 / 10_000.0
        perim_km_series = perims_m / 1_000.0
        total_area_km2 = round(float(area_km2_series.sum()), 4)
        total_area_ha = round(float(area_ha_series.sum()), 2)
        total_perimeter_km = round(float(perim_km_series.sum()), 4)
        metric_crs_str = str(metric_crs)
    else:
        area_km2_series = pd.Series([None] * len(gdf), index=gdf.index)
        area_ha_series = pd.Series([None] * len(gdf), index=gdf.index)
        perim_km_series = pd.Series([None] * len(gdf), index=gdf.index)
        total_area_km2 = None
        total_area_ha = None
        total_perimeter_km = None
        metric_crs_str = None

    # Build feature summary table
    attr_cols = [c for c in gdf.columns if c != gdf.geometry.name]
    feature_rows = []
    for idx, row in gdf.iterrows():
        feat_info = {
            "feature_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
            "geometry_type": row.geometry.geom_type,
            "is_valid": bool(row.geometry.is_valid),
            "area_km2": round(float(area_km2_series.loc[idx]), 4)
            if pd.notna(area_km2_series.loc[idx]) else None,
            "area_ha": round(float(area_ha_series.loc[idx]), 2)
            if pd.notna(area_ha_series.loc[idx]) else None,
            "perimeter_km": round(float(perim_km_series.loc[idx]), 4)
            if pd.notna(perim_km_series.loc[idx]) else None,
        }
        # Include up to 5 readable attribute columns
        for col in attr_cols[:5]:
            val = row[col]
            feat_info[str(col)] = None if pd.isna(val) else str(val)
        feature_rows.append(feat_info)

    # Spatial overlap check with satellite raster
    overlaps_raster = None
    overlap_pct = None
    overlap_area_km2 = None
    gdf_in_raster_crs = gdf

    if raster_path is not None and vec_crs is not None and raster_crs is not None:
        if not crs_match:
            gdf_in_raster_crs = gdf.to_crs(raster_crs)
            reprojected_for_raster = True
        else:
            gdf_in_raster_crs = gdf.copy()

        union_geom = gdf_in_raster_crs.geometry.union_all()
        inter_geom = union_geom.intersection(raster_poly)
        overlaps_raster = bool(not inter_geom.is_empty)

        if raster_crs.is_projected and union_geom.area > 0:
            overlap_pct = round((inter_geom.area / union_geom.area) * 100.0, 2)
            overlap_area_km2 = round(inter_geom.area / 1_000_000.0, 4)
        elif overlaps_raster and metric_crs is not None:
            u_m = gpd.GeoSeries([union_geom], crs=raster_crs).to_crs(metric_crs).iloc[0]
            i_m = gpd.GeoSeries([inter_geom], crs=raster_crs).to_crs(metric_crs).iloc[0]
            if u_m.area > 0:
                overlap_pct = round((i_m.area / u_m.area) * 100.0, 2)
                overlap_area_km2 = round(i_m.area / 1_000_000.0, 4)

    bounds = [round(float(x), 6) for x in gdf.total_bounds.tolist()]

    projection_status = (
        "MISSING_VECTOR_CRS"
        if vec_crs is None
        else (
            "MATCH"
            if crs_match is True
            else ("REPROJECTED_TO_RASTER" if crs_match is False else "VECTOR_CRS_ONLY")
        )
    )

    summary = {
        "vector_file": vector_path.name,
        "vector_path": str(vector_path),
        "feature_count_original": original_count,
        "feature_count_valid": len(gdf),
        "null_or_empty_geometries": null_or_empty,
        "invalid_geometries_before": invalid_before,
        "invalid_geometries_after": invalid_after,
        "geometry_types": geom_types,
        "vector_crs": str(vec_crs) if vec_crs else None,
        "vector_crs_is_projected": bool(vec_crs.is_projected) if vec_crs else None,
        "reference_raster": raster_path.name if raster_path else None,
        "reference_raster_crs": str(raster_crs) if raster_crs else None,
        "projection_status": projection_status,
        "crs_match": crs_match,
        "reprojected_to_match_raster": reprojected_for_raster,
        "metric_crs_used": metric_crs_str,
        "total_area_km2": total_area_km2,
        "total_area_ha": total_area_ha,
        "total_perimeter_km": total_perimeter_km,
        "bounds": bounds,
        "overlaps_raster": overlaps_raster,
        "overlap_percentage": overlap_pct,
        "overlap_area_km2": overlap_area_km2,
    }

    return summary, feature_rows, gdf, gdf_in_raster_crs, raster_poly, raster_crs


# ==========================================
# CLIP VECTOR TO SATELLITE FOOTPRINT
# ==========================================

def clip_vector_to_raster(gdf_in_raster_crs, raster_poly, raster_crs, vector_stem="AOI"):
    clipped = gpd.clip(gdf_in_raster_crs, raster_poly)
    clipped = clipped[clipped.geometry.notna() & (~clipped.geometry.is_empty)].copy()

    if len(clipped) == 0:
        raise ValueError("Vector AOI does not overlap the selected satellite raster.")

    clipped_geojson = VECTOR_OUT_DIR / f"CLIPPED_{vector_stem}_VECTOR.geojson"
    clipped_gpkg = VECTOR_OUT_DIR / f"CLIPPED_{vector_stem}_VECTOR.gpkg"
    clipped_zip = VECTOR_OUT_DIR / f"CLIPPED_{vector_stem}_SHAPEFILE.zip"

    # GeoPackage in matched raster CRS (preserves metric projection)
    clipped.to_file(clipped_gpkg, driver="GPKG")

    # GeoJSON in EPSG:4326 (web / GIS standard)
    clipped_wgs84 = clipped.to_crs("EPSG:4326")
    clipped_wgs84.to_file(clipped_geojson, driver="GeoJSON")

    # Shapefile zip (if homogeneous geometry types)
    shp_exported = None
    shp_note = None
    try:
        gtypes = set(clipped.geometry.geom_type.dropna().unique().tolist())
        # Ignore Multi* vs single distinction of same base type
        base_types = {t.replace("Multi", "") for t in gtypes}
        if len(base_types) == 1:
            _export_shapefile_zip(clipped, clipped_zip)
            shp_exported = str(clipped_zip)
        else:
            shp_note = f"Shapefile skipped due to mixed geometry types: {sorted(gtypes)}."
    except Exception as error:
        shp_note = f"Shapefile export skipped: {error}"

    # Compute clipped area
    metric_crs = _get_metric_crs(clipped, raster_crs=raster_crs)
    clipped_area_km2 = None
    clipped_area_ha = None
    if metric_crs is not None:
        c_m = clipped.to_crs(metric_crs)
        clipped_area_km2 = round(float(c_m.geometry.area.sum() / 1_000_000.0), 4)
        clipped_area_ha = round(float(c_m.geometry.area.sum() / 10_000.0), 2)

    return {
        "clipped_feature_count": len(clipped),
        "clipped_area_km2": clipped_area_km2,
        "clipped_area_ha": clipped_area_ha,
        "clipped_crs": str(clipped.crs),
        "geojson": str(clipped_geojson),
        "gpkg": str(clipped_gpkg),
        "shapefile_zip": shp_exported,
        "note": shp_note,
    }, clipped


# ==========================================
# CLIP SATELLITE RASTER TO VECTOR AOI
# ==========================================

def _create_clipped_raster_preview(clipped_tif, raster_stem):
    preview_path = VECTOR_OUT_DIR / f"CLIPPED_{raster_stem}.png"
    with rasterio.open(clipped_tif) as src:
        nodata = src.nodata
        count = src.count
        data = src.read(masked=True)
        if nodata is not None and np.isfinite(nodata):
            data = np.ma.masked_where(data == nodata, data)

    fig, ax = plt.subplots(figsize=(9, 8))

    is_ndvi = "ndvi" in raster_stem.lower() and count == 1

    if is_ndvi:
        arr = data[0].astype(np.float32)
        cmap = plt.get_cmap("RdYlGn").copy()
        cmap.set_bad(color="#1a1a1a")
        im = ax.imshow(arr, cmap=cmap, vmin=-0.2, vmax=0.85)
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        cbar.set_label("NDVI")
    elif count >= 3:
        # Use NIR/RED/GREEN (3,2,1) for 4-band stack, else (1,2,3)
        band_order = [2, 1, 0] if count == 4 else [0, 1, 2]
        h, w = data.shape[1], data.shape[2]
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        for out_i, src_i in enumerate(band_order):
            band = data[src_i].astype(np.float32)
            valid = band.compressed()
            if valid.size == 0:
                continue
            lo, hi = np.percentile(valid, [2, 98])
            if hi <= lo:
                hi = lo + 1.0
            rgb[:, :, out_i] = np.clip((band.filled(lo) - lo) / (hi - lo), 0.0, 1.0)
        # Keep masked pixels dark
        if np.ma.is_masked(data[band_order[0]]):
            rgb[np.ma.getmaskarray(data[band_order[0]])] = 0.08
        ax.imshow(rgb)
    else:
        arr = data[0].astype(np.float32)
        valid = arr.compressed()
        lo, hi = np.percentile(valid, [2, 98]) if valid.size > 0 else (0.0, 1.0)
        cmap = plt.get_cmap("gray").copy()
        cmap.set_bad(color="#1a1a1a")
        im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)

    ax.set_title(f"Clipped AOI Raster: {raster_stem}", fontsize=12, pad=10)
    ax.axis("off")
    fig.savefig(preview_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return preview_path


def clip_raster_to_aoi(gdf_in_raster_crs, raster_path, vector_stem="AOI"):
    raster_path = Path(raster_path)
    shapes = [mapping(geom) for geom in gdf_in_raster_crs.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        raise ValueError("No valid geometries available to clip raster.")

    # Only polygon/multipolygon geometries can mask-clip a raster cleanly
    poly_shapes = [
        mapping(geom)
        for geom in gdf_in_raster_crs.geometry
        if geom is not None and not geom.is_empty and geom.geom_type in ("Polygon", "MultiPolygon")
    ]
    if not poly_shapes:
        raise ValueError(
            "Raster clipping requires Polygon or MultiPolygon vector geometries. "
            "Buffer Point/Line features first."
        )

    with rasterio.open(raster_path) as src:
        dtype = np.dtype(src.dtypes[0])
        if src.nodata is not None:
            out_nodata = src.nodata
        elif np.issubdtype(dtype, np.floating):
            out_nodata = -9999.0
        else:
            out_nodata = 0

        out_image, out_transform = rasterio_mask(
            src,
            poly_shapes,
            crop=True,
            filled=True,
            nodata=out_nodata,
        )

        out_meta = src.meta.copy()
        out_h, out_w = out_image.shape[1], out_image.shape[2]
        out_meta.update(
            driver="GTiff",
            height=out_h,
            width=out_w,
            transform=out_transform,
            nodata=out_nodata,
            compress="deflate",
        )
        if min(out_h, out_w) >= 256:
            out_meta.update(tiled=True, blockxsize=256, blockysize=256)
        else:
            out_meta.pop("tiled", None)
            out_meta.pop("blockxsize", None)
            out_meta.pop("blockysize", None)

        raster_stem = raster_path.stem
        out_tif = VECTOR_OUT_DIR / f"CLIPPED_{vector_stem}_{raster_stem}.tif"

        with rasterio.open(out_tif, "w", **out_meta) as dst:
            dst.write(out_image)
            for idx in range(1, src.count + 1):
                desc = src.descriptions[idx - 1]
                if desc:
                    dst.set_band_description(idx, desc)

    preview_png = _create_clipped_raster_preview(out_tif, f"{vector_stem}_{raster_stem}")

    return {
        "source_raster": str(raster_path),
        "clipped_geotiff": str(out_tif),
        "quicklook_png": str(preview_png),
        "width": int(out_w),
        "height": int(out_h),
        "bands": int(out_image.shape[0]),
        "nodata": float(out_nodata) if isinstance(out_nodata, (int, float, np.number)) else out_nodata,
    }


# ==========================================
# OVERVIEW FOOTPRINT MAP
# ==========================================

def create_overview_map(gdf_in_raster_crs, raster_poly=None, crs_label=None):
    map_path = VECTOR_OUT_DIR / "VECTOR_AOI_MAP.png"

    fig, ax = plt.subplots(figsize=(9, 8))

    if raster_poly is not None:
        gpd.GeoSeries([raster_poly]).boundary.plot(
            ax=ax,
            color="#1f77b4",
            linewidth=2.0,
            linestyle="--",
            label="Satellite Raster Extent",
        )
        gpd.GeoSeries([raster_poly]).plot(
            ax=ax,
            color="#1f77b4",
            alpha=0.08,
        )

    gdf_in_raster_crs.plot(
        ax=ax,
        color="#2ca02c",
        alpha=0.35,
        edgecolor="#0b5345",
        linewidth=1.5,
        label="Vector AOI",
    )

    title = "Vector AOI vs Satellite Raster Extent"
    if crs_label:
        title += f"\nCRS: {crs_label}"
    ax.set_title(title, fontsize=12, pad=10)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.grid(True, linestyle=":", alpha=0.5)

    handles = []
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if raster_poly is not None:
        handles.append(
            Line2D([0], [0], color="#1f77b4", lw=2, ls="--", label="Satellite Extent")
        )
    handles.append(
        Patch(facecolor="#2ca02c", edgecolor="#0b5345", alpha=0.45, label="Vector AOI")
    )
    ax.legend(handles=handles, loc="best")

    fig.savefig(map_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return map_path


# ==========================================
# PUBLIC ENTRYPOINT
# ==========================================

def run_vector_analysis(
    vector_path=None,
    raster_path=None,
    clip_vector=True,
    clip_raster=True,
    fix_invalid=True,
):
    print("\n================================")
    print(" VECTOR ANALYSIS & AOI CLIP AGENT")
    print("================================")

    if vector_path is None:
        vectors = list_vector_files()
        if not vectors:
            raise FileNotFoundError(
                f"No vector files found in {VECTOR_DIR}. "
                "Upload a Shapefile (.zip/.shp), GeoJSON, GeoPackage, or KML first."
            )
        vector_path = vectors[0]
    else:
        vector_path = Path(vector_path)

    if raster_path is None:
        rasters = list_raster_targets()
        raster_path = rasters[0] if rasters else None
    else:
        raster_path = Path(raster_path)

    print("Vector input:", vector_path.name)
    print("Reference raster:", raster_path.name if raster_path else "None")

    summary, feature_rows, gdf, gdf_in_raster_crs, raster_poly, raster_crs = (
        analyze_vector(vector_path, raster_path=raster_path, fix_invalid=fix_invalid)
    )

    print("Projection status:", summary["projection_status"])
    print("Total Area (km2):", summary["total_area_km2"])
    print("Overlap %:", summary["overlap_percentage"])

    # Overview map
    map_path = create_overview_map(
        gdf_in_raster_crs,
        raster_poly=raster_poly,
        crs_label=summary["reference_raster_crs"] or summary["vector_crs"],
    )

    vector_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in vector_path.stem)

    clipped_vector_info = None
    clipped_raster_info = None
    clip_errors = []

    if raster_path is not None and summary["vector_crs"] is not None:
        if clip_vector:
            try:
                print("Clipping vector AOI to satellite footprint...")
                clipped_vector_info, _ = clip_vector_to_raster(
                    gdf_in_raster_crs, raster_poly, raster_crs, vector_stem=vector_stem
                )
            except Exception as error:
                clip_errors.append(f"Vector clip failed: {error}")

        if clip_raster:
            try:
                if summary["overlaps_raster"] is False:
                    raise ValueError("Vector AOI does not overlap the selected satellite raster.")
                print("Clipping satellite raster to vector AOI...")
                clipped_raster_info = clip_raster_to_aoi(
                    gdf_in_raster_crs, raster_path, vector_stem=vector_stem
                )
            except Exception as error:
                clip_errors.append(f"Raster clip failed: {error}")
    elif raster_path is not None and summary["vector_crs"] is None:
        clip_errors.append(
            "Vector file has no CRS defined. Cannot reproject or clip to satellite raster."
        )

    # Save CSV feature summary
    csv_path = VECTOR_OUT_DIR / "VECTOR_FEATURES_SUMMARY.csv"
    pd.DataFrame(feature_rows).to_csv(csv_path, index=False, encoding="utf-8")

    # Save JSON report
    report = {
        "module": "Vector Analysis & AOI Clip",
        "summary": summary,
        "clipped_vector": clipped_vector_info,
        "clipped_raster": clipped_raster_info,
        "overview_map": str(map_path),
        "features_csv": str(csv_path),
        "warnings": clip_errors,
        "status": "SUCCESS" if not clip_errors else "PARTIAL",
    }

    json_path = VECTOR_OUT_DIR / "VECTOR_ANALYSIS_REPORT.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n================================")
    print(" VECTOR ANALYSIS COMPLETED")
    print("================================")
    print("Status:", report["status"])
    print("Report JSON:", json_path)
    print("Features CSV:", csv_path)
    print("Overview Map:", map_path)
    if clipped_vector_info:
        print("Clipped Vector GeoJSON:", clipped_vector_info["geojson"])
        print("Clipped Vector GPKG:", clipped_vector_info["gpkg"])
    if clipped_raster_info:
        print("Clipped Raster GeoTIFF:", clipped_raster_info["clipped_geotiff"])
    for err in clip_errors:
        print("WARNING:", err)

    return report


def main():
    run_vector_analysis()


if __name__ == "__main__":
    main()
