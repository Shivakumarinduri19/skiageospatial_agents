"""
Spatial Decision Intelligence Engine (MCDA + Constraints + Sensitivity Robustness).

Transforms descriptive Earth Observation layers (Dynamic World LULC, SRTM DEM,
CHIRPS Rainfall, AlphaEarth Change, Open Buildings 2.5D/Temporal, OSM POIs) into
ranked, explainable, constraint-checked candidate zones (GeoJSON + CSV + PNG + JSON).

Supports 3 decision archetypes:
  1. `facility_siting`       — Healthcare / emergency shelter / school siting
  2. `flood_priority`        — Flood exposure & relief prioritization
  3. `urban_growth_targeting` — Urban expansion & infrastructure zoning
"""

from pathlib import Path
import json
import re

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rasterio_mask
import requests
from shapely.geometry import box, mapping

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
DECISION_DIR = OUTPUT_DIR / "DECISION"
DECISION_DIR.mkdir(parents=True, exist_ok=True)


ARCHETYPE_CONFIGS = {
    "facility_siting": {
        "title": "Facility & Emergency Shelter Siting",
        "weights": {
            "underserved_poi_gap": 0.35,
            "building_demand": 0.30,
            "terrain_flatness": 0.20,
            "land_suitability": 0.15,
        },
        "required_tools": ["compute_lulc", "srtm_dem", "open_buildings", "find_pois"],
    },
    "flood_priority": {
        "title": "Flood Exposure & Relief Prioritization",
        "weights": {
            "low_elevation_risk": 0.30,
            "rainfall_intensity": 0.25,
            "water_proximity_or_share": 0.20,
            "built_exposure": 0.25,
        },
        "required_tools": ["compute_lulc", "srtm_dem", "chirps_rainfall", "sar_flood", "open_buildings"],
    },
    "urban_growth_targeting": {
        "title": "Urban Expansion & Infrastructure Targeting",
        "weights": {
            "alphaearth_change": 0.35,
            "building_growth": 0.30,
            "terrain_flatness": 0.20,
            "developable_land": 0.15,
        },
        "required_tools": ["alphaearth_change", "open_buildings", "srtm_dem", "compute_lulc"],
    },
    "agri_drought": {
        "title": "Agriculture & Drought Stress Intelligence",
        "weights": {
            "cropland_share": 0.30,
            "vegetation_stress_low_ndvi": 0.30,
            "rainfall_deficit": 0.25,
            "thermal_heat_stress": 0.15,
        },
        "required_tools": ["compute_lulc", "compute_ndvi", "chirps_rainfall", "era5_temperature"],
    },
    "forest_fire_risk": {
        "title": "Wildfire Burn & Forest Conservation Intelligence",
        "weights": {
            "burn_or_canopy_loss": 0.35,
            "forest_cover_density": 0.25,
            "thermal_heat_stress": 0.20,
            "terrain_steepness": 0.20,
        },
        "required_tools": ["compute_lulc", "srtm_dem", "era5_temperature", "compute_index_change"],
    },
}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def extract_decision_request(prompt):
    """Detect prescriptive / decision-intelligence intent from user prompt."""
    text = str(prompt or "").lower()
    if re.search(
        r"\b(best\s+(place|site|location)s?|where\s+should\s+we\s+(build|site|place|locate)|"
        r"site\s+selection|suitability|new\s+(hospital|clinic|shelter|school)|facility\s+siting)\b",
        text,
    ):
        return "facility_siting"
    if re.search(
        r"\b(flood\s+(risk|priority|exposure|hotspot|vulnerable)|relief\s+priorit|"
        r"disaster\s+(risk|priority|exposure)|most\s+vulnerable\s+to\s+flood)\b",
        text,
    ):
        return "flood_priority"
    if re.search(
        r"\b(urban\s+(expansion|growth\s+hotspot|zoning|priority)|"
        r"prioritize\s+(urban|infrastructure|development)|decision\s+intelligence|recommend\s+zones?)\b",
        text,
    ):
        return "urban_growth_targeting"
    if re.search(
        r"\b(drought|crop\s+stress|agri(culture|cultural)?\s+(priority|risk|stress|advisory)|"
        r"irrigation\s+priority|water\s+stress\s+crops?)\b",
        text,
    ):
        return "agri_drought"
    if re.search(
        r"\b(wildfire|fire\s+(risk|priority|hotspot)|burn\s+(priority|severity\s+zones?)|"
        r"forest\s+(conservation|protection|loss)\s+priority)\b",
        text,
    ):
        return "forest_fire_risk"
    return None


def _find_matching_file(files, patterns, suffixes):
    for p in reversed(list(files or [])):
        po = Path(p)
        if not po.exists():
            continue
        nl = po.name.lower()
        if any(pat in nl for pat in patterns) and po.suffix.lower() in suffixes:
            return po
    return None


def _discover_disk_artifacts(aoi_name, existing_files):
    """Supplement context['files'] with any existing AOI outputs on disk."""
    safe = _safe(aoi_name).lower()
    found = list(existing_files or [])
    for folder in ("LULC", "CLIMATE_TERRAIN", "FOUNDATION_MODELS", "POI", "INDEX_CHANGE", "SAR", "NDVI"):
        d = OUTPUT_DIR / folder
        if not d.exists():
            continue
        for p in d.glob("*"):
            if p.is_file() and safe in p.name.lower() and str(p) not in found:
                found.append(str(p))
    return found


def _build_analysis_grid(aoi_proj, target_cells=96):
    """Partition AOI into ~`target_cells` equal-area square zones in UTM CRS."""
    union_geom = aoi_proj.geometry.union_all()
    minx, miny, maxx, maxy = union_geom.bounds
    width = max(1.0, maxx - minx)
    height = max(1.0, maxy - miny)
    area_m2 = max(1.0, union_geom.area)
    cell_size = max(250.0, float(np.sqrt(area_m2 / max(12, target_cells))))

    xs = np.arange(minx, maxx, cell_size)
    ys = np.arange(miny, maxy, cell_size)
    cells = []
    cid = 1
    for x0 in xs:
        for y0 in ys:
            g = box(x0, y0, x0 + cell_size, y0 + cell_size).intersection(union_geom)
            if not g.is_empty and g.area >= 0.15 * (cell_size ** 2):
                cells.append({"zone_id": f"Z{cid:03d}", "area_km2": round(g.area / 1e6, 3), "geometry": g})
                cid += 1
    if not cells:
        cells.append({"zone_id": "Z001", "area_km2": round(area_m2 / 1e6, 3), "geometry": union_geom})
    return gpd.GeoDataFrame(cells, crs=aoi_proj.crs)


def _sample_raster_per_zone(grid_gdf, raster_path, mode="mean", water_class=0, forest_class=1):
    """Sample mean / min / class-share from a GeoTIFF for every grid zone."""
    n = len(grid_gdf)
    if raster_path is None or not Path(raster_path).exists():
        return [None] * n

    vals_out = [None] * n
    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        g_proj = grid_gdf.to_crs(src.crs)
        for i, geom in enumerate(g_proj.geometry):
            try:
                arr, _ = rasterio_mask(src, [mapping(geom)], crop=True, filled=False)
                band = arr[0]
                if np.ma.isMaskedArray(band):
                    valid = band.compressed()
                else:
                    valid = band.ravel()
                if nodata is not None and np.isfinite(nodata):
                    valid = valid[valid != nodata]
                valid = valid[np.isfinite(valid)]
                if valid.size == 0:
                    continue
                if mode == "mean":
                    vals_out[i] = float(np.mean(valid))
                elif mode == "water_pct":
                    vals_out[i] = float(np.mean(valid == water_class) * 100.0)
                elif mode == "forest_pct":
                    vals_out[i] = float(np.mean(valid == forest_class) * 100.0)
                elif mode == "built_pct":
                    vals_out[i] = float(np.mean(valid == 6) * 100.0)
                elif mode == "crops_pct":
                    vals_out[i] = float(np.mean(valid == 4) * 100.0)
                elif mode == "slope_proxy_deg":
                    # Compute local gradient slope in degrees from DEM cell resolution
                    rx = abs(src.res[0]) if src.res else 100.0
                    ry = abs(src.res[1]) if src.res else 100.0
                    raw = band.filled(np.nan).astype(np.float32) if np.ma.isMaskedArray(band) else band.astype(np.float32)
                    if nodata is not None and np.isfinite(nodata):
                        raw = np.where(raw == nodata, np.nan, raw)
                    if raw.shape[0] >= 2 and raw.shape[1] >= 2:
                        gy, gx = np.gradient(raw, ry, rx)
                        slp = np.degrees(np.arctan(np.hypot(gx, gy)))
                        slp_v = slp[np.isfinite(slp)]
                        vals_out[i] = float(np.mean(slp_v)) if slp_v.size else 0.0
                    else:
                        vals_out[i] = 0.0
            except Exception:
                continue
    return vals_out


def _norm_series(vals, invert=False, default=0.5):
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or (np.max(finite) - np.min(finite)) < 1e-9:
        return np.full(len(vals), default, dtype=np.float64)
    lo, hi = float(np.min(finite)), float(np.max(finite))
    norm = (arr - lo) / (hi - lo)
    norm = np.where(np.isfinite(norm), norm, default)
    if invert:
        norm = 1.0 - norm
    return np.clip(norm, 0.0, 1.0)


def _sensitivity_robustness(criteria_matrix, weights, excluded_mask, top1_idx):
    """Perturb each criterion weight by +/- 15% and measure how often Rank #1 stays #1."""
    if top1_idx is None or not any(~excluded_mask):
        return 0.0
    keys = list(weights.keys())
    trials = 0
    kept = 0
    for k in keys:
        for mult in (0.85, 1.15):
            w_mod = dict(weights)
            w_mod[k] = w_mod[k] * mult
            w_sum = sum(w_mod.values()) or 1.0
            scores = np.zeros(len(excluded_mask), dtype=np.float64)
            for ck, cw in w_mod.items():
                scores += (cw / w_sum) * criteria_matrix[ck]
            scores[excluded_mask] = -1.0
            trials += 1
            if int(np.argmax(scores)) == int(top1_idx):
                kept += 1
    return round((kept / max(1, trials)) * 100.0, 1)


def _osrm_drive_to_nearest_poi(zone_lat, zone_lon, pois_gdf):
    """Query OSRM public router for real road distance (km) & drive time (min) to nearest POI."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    if pois_gdf is None or pois_gdf.empty:
        return None, None, None
    try:
        # Pick nearest POI by Euclidean/degree distance, then query OSRM
        pts = pois_gdf.to_crs("EPSG:4326")
        d2 = (pts.geometry.y - zone_lat) ** 2 + (pts.geometry.x - zone_lon) ** 2
        idx = int(d2.idxmin())
        row = pts.loc[idx]
        p_lat, p_lon = float(row.geometry.y), float(row.geometry.x)
        p_name = str(row.get("display_name") or row.get("name") or "Nearest POI")
        url = f"https://router.project-osrm.org/route/v1/driving/{zone_lon:.6f},{zone_lat:.6f};{p_lon:.6f},{p_lat:.6f}"
        r = requests.get(url, params={"overview": "false"}, timeout=8)
        if r.status_code == 200:
            data = r.json()
            if data.get("routes"):
                rt = data["routes"][0]
                return round(rt["distance"] / 1000.0, 2), round(rt["duration"] / 60.0, 1), p_name
    except Exception:
        pass
    return None, None, None


def _load_ground_evidence(grid, utm_crs, aoi_name):
    """
    Discover & spatially match real ground-truth municipal/field datasets
    (e.g., hyderabad_data/*.kml, hyderabad_census_data.csv, data/points/*) to the AOI grid.
    """
    n = len(grid)
    res = {
        "flood_dist_m": [None] * n,
        "flood_hits_1km": [0] * n,
        "fire_dist_km": [None] * n,
        "fire_gdf": None,
        "flood_gdf": None,
        "poll_dist_km": [None] * n,
        "census_summary": None,
        "layers_used": [],
    }
    if grid.empty:
        return res

    minx, miny, maxx, maxy = grid.total_bounds
    pad = 2500.0

    def _overlaps(gdf):
        if gdf is None or gdf.empty:
            return False
        gx0, gy0, gx1, gy1 = gdf.total_bounds
        return not (gx1 < minx - pad or gx0 > maxx + pad or gy1 < miny - pad or gy0 > maxy + pad)

    search_dirs = [BASE_DIR / "hyderabad_data", BASE_DIR / "data" / "points", BASE_DIR / "data" / "vectors"]
    for d in search_dirs:
        if not d.exists():
            continue
        for fp in sorted(d.iterdir()):
            if not fp.is_file() or fp.suffix.lower() not in (".kml", ".geojson", ".json", ".gpkg", ".shp"):
                continue
            lname = fp.name.lower()
            try:
                gdf = gpd.read_file(fp).to_crs(utm_crs)
            except Exception:
                continue
            if not _overlaps(gdf):
                continue

            if "flood" in lname and res["flood_gdf"] is None:
                res["flood_gdf"] = gdf
                u = gdf.geometry.union_all()
                res["flood_dist_m"] = [round(float(g.centroid.distance(u)), 1) for g in grid.geometry]
                res["flood_hits_1km"] = [
                    int(sum(1 for pt in gdf.geometry if g.centroid.distance(pt) <= 1000.0))
                    for g in grid.geometry
                ]
                res["layers_used"].append(f"Ground Flood Hotspots ({fp.name})")
            elif "fire" in lname and res["fire_gdf"] is None:
                res["fire_gdf"] = gdf
                u = gdf.geometry.union_all()
                res["fire_dist_km"] = [round(float(g.centroid.distance(u) / 1000.0), 2) for g in grid.geometry]
                res["layers_used"].append(f"Ground Fire Stations ({fp.name})")
            elif "pollution" in lname:
                u = gdf.geometry.union_all()
                res["poll_dist_km"] = [round(float(g.centroid.distance(u) / 1000.0), 2) for g in grid.geometry]
                res["layers_used"].append(f"Ground Pollution Monitors ({fp.name})")

    census_csv = BASE_DIR / "hyderabad_data" / "hyderabad_census_data.csv"
    if census_csv.exists() and "HYDERABAD" in str(aoi_name).upper():
        try:
            cdf = pd.read_csv(census_csv)
            res["census_summary"] = {
                "wards": int(len(cdf)),
                "total_population": int(cdf["TOT_P"].sum()) if "TOT_P" in cdf.columns else None,
                "total_households": int(cdf["No_HH"].sum()) if "No_HH" in cdf.columns else None,
            }
            res["layers_used"].append("Municipal Census (108 Wards)")
        except Exception:
            pass

    return res


def run_decision_analysis(aoi_gdf, aoi_name, archetype="facility_siting", files=None, stats=None, weights_override=None, auto_pull_osm=True):
    """
    Run spatial Multi-Criteria Decision Analysis (MCDA) for `archetype` over `aoi_gdf`.
    Returns ranked GeoJSON, Top-5 CSV, dark-mode PNG map, sensitivity robustness, OSRM drive times, and JSON report.
    """
    if archetype not in ARCHETYPE_CONFIGS:
        archetype = "facility_siting"
    cfg = ARCHETYPE_CONFIGS[archetype]
    safe = _safe(aoi_name)

    wgs84 = aoi_gdf.to_crs("EPSG:4326") if aoi_gdf.crs is not None else aoi_gdf.set_crs("EPSG:4326")
    try:
        utm_crs = wgs84.estimate_utm_crs()
    except Exception:
        utm_crs = "EPSG:3857"
    aoi_proj = wgs84.to_crs(utm_crs)

    grid = _build_analysis_grid(aoi_proj, target_cells=96)
    all_files = _discover_disk_artifacts(aoi_name, files)

    lulc_tif = _find_matching_file(all_files, ("lulc_", "_dw"), (".tif", ".tiff"))
    dem_tif = _find_matching_file(all_files, ("dem_", "srtm"), (".tif", ".tiff"))
    rain_tif = _find_matching_file(all_files, ("rainfall_", "chirps"), (".tif", ".tiff"))
    ae_tif = _find_matching_file(all_files, ("alphaearth_change", "ae_change"), (".tif", ".tiff"))
    ob_tif = _find_matching_file(all_files, ("open_buildings", "building_growth"), (".tif", ".tiff"))
    sar_tif = _find_matching_file(all_files, ("sar_flood",), (".tif", ".tiff"))
    ndvi_tif = _find_matching_file(all_files, ("_ndvi", "ndvi_"), (".tif", ".tiff"))
    temp_tif = _find_matching_file(all_files, ("temp_", "era5"), (".tif", ".tiff"))
    dnbr_tif = _find_matching_file(all_files, ("dnbr_", "delta_ndvi"), (".tif", ".tiff"))
    poi_geojson = _find_matching_file(all_files, ("pois_",), (".geojson",))
    if poi_geojson is None and auto_pull_osm:
        try:
            from agent import poi_agent

            osm_cat = {
                "facility_siting": "hospitals",
                "flood_priority": "shelters",
                "urban_growth_targeting": "schools",
            }.get(archetype, "hospitals")
            poi_rep = poi_agent.find_pois(aoi_gdf, aoi_name, category=osm_cat)
            gj_cand = next(
                (p for p in poi_rep.get("outputs", {}).values() if str(p).endswith(".geojson")),
                None,
            )
            if gj_cand and Path(gj_cand).exists():
                poi_geojson = Path(gj_cand)
        except Exception:
            pass
    bldg_geojson = _find_matching_file(all_files, ("building_footprints",), (".geojson",))

    # Extract raw spatial indicators per zone
    water_pct = _sample_raster_per_zone(grid, lulc_tif, mode="water_pct")
    forest_pct = _sample_raster_per_zone(grid, lulc_tif, mode="forest_pct")
    built_pct = _sample_raster_per_zone(grid, lulc_tif, mode="built_pct")
    crops_pct = _sample_raster_per_zone(grid, lulc_tif, mode="crops_pct")
    elev_m = _sample_raster_per_zone(grid, dem_tif, mode="mean")
    slope_deg = _sample_raster_per_zone(grid, dem_tif, mode="slope_proxy_deg")
    rain_mm = _sample_raster_per_zone(grid, rain_tif, mode="mean")
    temp_c = _sample_raster_per_zone(grid, temp_tif, mode="mean")
    ndvi_val = _sample_raster_per_zone(grid, ndvi_tif, mode="mean")
    dnbr_val = _sample_raster_per_zone(grid, dnbr_tif, mode="mean")
    ae_chg = _sample_raster_per_zone(grid, ae_tif, mode="mean")
    ob_growth = _sample_raster_per_zone(grid, ob_tif, mode="mean")
    sar_vv = _sample_raster_per_zone(grid, sar_tif, mode="mean")

    # Ground-based municipal / field evidence (KML hotspots, fire stations, pollution, census)
    ground = _load_ground_evidence(grid, utm_crs, aoi_name)

    # Distance to nearest OSM POI (km) & building count per zone
    poi_dist_km = [None] * len(grid)
    pois_gdf = None
    if poi_geojson is not None:
        try:
            pois_gdf = gpd.read_file(poi_geojson).to_crs(utm_crs)
            if not pois_gdf.empty:
                poi_union = pois_gdf.geometry.union_all()
                poi_dist_km = [round(float(g.centroid.distance(poi_union) / 1000.0), 2) for g in grid.geometry]
        except Exception:
            pois_gdf = None
    if pois_gdf is None and ground["fire_gdf"] is not None:
        pois_gdf = ground["fire_gdf"]
        poi_dist_km = ground["fire_dist_km"]

    bldg_counts = [0] * len(grid)
    if bldg_geojson is not None:
        try:
            bgdf = gpd.read_file(bldg_geojson).to_crs(utm_crs)
            if not bgdf.empty:
                joined = gpd.sjoin(bgdf[["geometry"]], grid[["zone_id", "geometry"]], how="inner", predicate="intersects")
                cnt_map = joined.groupby("zone_id").size().to_dict()
                bldg_counts = [int(cnt_map.get(zid, 0)) for zid in grid["zone_id"]]
        except Exception:
            pass

    # Build normalized criteria matrix & hard exclusions per archetype
    n = len(grid)
    excluded = np.zeros(n, dtype=bool)
    excl_reasons = [""] * n

    if archetype == "facility_siting":
        for i in range(n):
            reasons = []
            if water_pct[i] is not None and water_pct[i] > 40.0:
                reasons.append(f"Water={water_pct[i]:.0f}%")
            if slope_deg[i] is not None and slope_deg[i] > 15.0:
                reasons.append(f"Slope={slope_deg[i]:.1f}°>15°")
            if forest_pct[i] is not None and forest_pct[i] > 85.0:
                reasons.append(f"DenseForest={forest_pct[i]:.0f}%")
            if reasons:
                excluded[i] = True
                excl_reasons[i] = "; ".join(reasons)

        demand_raw = [
            (bldg_counts[i] if any(bldg_counts) else (built_pct[i] if built_pct[i] is not None else 0.0))
            for i in range(n)
        ]
        criteria = {
            "underserved_poi_gap": _norm_series(poi_dist_km, invert=False, default=0.5),
            "building_demand": _norm_series(demand_raw, invert=False, default=0.5),
            "terrain_flatness": _norm_series(slope_deg, invert=True, default=0.6),
            "land_suitability": _norm_series(
                [(0.0 if water_pct[i] is None else water_pct[i]) + (0.0 if forest_pct[i] is None else forest_pct[i] * 0.6) for i in range(n)],
                invert=True,
                default=0.6,
            ),
        }

    elif archetype == "flood_priority":
        # Fuse SAR low-backscatter water signal, optical LULC water share, and ground flood hotspots
        combined_water = []
        for i in range(n):
            w_opt = water_pct[i]
            vv = sar_vv[i]
            sar_score = max(0.0, min(100.0, (-10.0 - vv) * 8.0)) if vv is not None else None
            g_dist = ground["flood_dist_m"][i]
            g_score = float(100.0 * np.exp(-g_dist / 900.0)) if g_dist is not None else None
            parts = [v for v in (w_opt, sar_score, g_score) if v is not None]
            combined_water.append(float(np.mean(parts)) if parts else None)
        criteria = {
            "low_elevation_risk": _norm_series(elev_m, invert=True, default=0.5),
            "rainfall_intensity": _norm_series(rain_mm, invert=False, default=0.5),
            "water_proximity_or_share": _norm_series(combined_water, invert=False, default=0.4),
            "built_exposure": _norm_series(
                [(bldg_counts[i] if any(bldg_counts) else (built_pct[i] if built_pct[i] is not None else 0.0)) for i in range(n)],
                invert=False,
                default=0.4,
            ),
        }

    elif archetype == "agri_drought":
        for i in range(n):
            if water_pct[i] is not None and water_pct[i] > 60.0:
                excluded[i] = True
                excl_reasons[i] = f"OpenWater={water_pct[i]:.0f}%"
            elif crops_pct[i] is not None and crops_pct[i] < 5.0:
                excluded[i] = True
                excl_reasons[i] = f"NonCrop={crops_pct[i]:.1f}%"
        criteria = {
            "cropland_share": _norm_series(crops_pct, invert=False, default=0.5),
            "vegetation_stress_low_ndvi": _norm_series(ndvi_val, invert=True, default=0.5),
            "rainfall_deficit": _norm_series(rain_mm, invert=True, default=0.5),
            "thermal_heat_stress": _norm_series(temp_c, invert=False, default=0.5),
        }

    elif archetype == "forest_fire_risk":
        for i in range(n):
            if water_pct[i] is not None and water_pct[i] > 50.0:
                excluded[i] = True
                excl_reasons[i] = f"Water={water_pct[i]:.0f}%"
        burn_signal = dnbr_val if any(v is not None for v in dnbr_val) else ae_chg
        criteria = {
            "burn_or_canopy_loss": _norm_series(burn_signal, invert=False, default=0.5),
            "forest_cover_density": _norm_series(forest_pct, invert=False, default=0.5),
            "thermal_heat_stress": _norm_series(temp_c, invert=False, default=0.5),
            "terrain_steepness": _norm_series(slope_deg, invert=False, default=0.5),
        }

    else:  # urban_growth_targeting
        for i in range(n):
            if water_pct[i] is not None and water_pct[i] > 50.0:
                excluded[i] = True
                excl_reasons[i] = f"Water={water_pct[i]:.0f}%"
        criteria = {
            "alphaearth_change": _norm_series(ae_chg, invert=False, default=0.5),
            "building_growth": _norm_series(ob_growth, invert=False, default=0.5),
            "terrain_flatness": _norm_series(slope_deg, invert=True, default=0.6),
            "developable_land": _norm_series(forest_pct, invert=True, default=0.5),
        }

    weights = dict(cfg["weights"])
    cal_path = DECISION_DIR / "CALIBRATED_WEIGHTS.json"
    if cal_path.exists():
        try:
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_data.get(archetype), dict):
                for k in list(weights.keys()):
                    if k in cal_data[archetype]:
                        weights[k] = float(cal_data[archetype][k])
        except Exception:
            pass
    if isinstance(weights_override, dict) and weights_override:
        for k in list(weights.keys()):
            if k in weights_override and float(weights_override[k]) >= 0:
                weights[k] = float(weights_override[k])
        w_tot = sum(weights.values())
        if w_tot > 0:
            weights = {k: round(v / w_tot, 4) for k, v in weights.items()}

    scores = np.zeros(n, dtype=np.float64)
    for ck, cw in weights.items():
        scores += cw * criteria[ck]
    scores = np.round(scores, 4)
    scores_ranked = np.where(excluded, -1.0, scores)

    order = np.argsort(-scores_ranked)
    ranks = np.zeros(n, dtype=int)
    top1_idx = int(order[0]) if not excluded[order[0]] else None
    r_num = 1
    for idx in order:
        if excluded[idx]:
            ranks[idx] = 0
        else:
            ranks[idx] = r_num
            r_num += 1

    robustness_pct = _sensitivity_robustness(criteria, weights, excluded, top1_idx)

    # Assemble attributes & human-readable rationale per zone
    grid["rank"] = ranks
    grid["priority_score"] = [0.0 if excluded[i] else float(scores[i]) for i in range(n)]
    grid["excluded"] = [bool(excluded[i]) for i in range(n)]
    grid["exclusion_reason"] = excl_reasons
    grid["suitability_tier"] = [
        "Excluded" if excluded[i] else (
            "Top Priority (Rank 1–3)" if 1 <= ranks[i] <= 3 else (
                "High" if scores[i] >= 0.60 else ("Moderate" if scores[i] >= 0.40 else "Low")
            )
        )
        for i in range(n)
    ]
    grid["elev_m"] = [round(elev_m[i], 1) if elev_m[i] is not None else None for i in range(n)]
    grid["slope_deg"] = [round(slope_deg[i], 2) if slope_deg[i] is not None else None for i in range(n)]
    grid["water_pct"] = [round(water_pct[i], 1) if water_pct[i] is not None else None for i in range(n)]
    grid["forest_pct"] = [round(forest_pct[i], 1) if forest_pct[i] is not None else None for i in range(n)]
    grid["crops_pct"] = [round(crops_pct[i], 1) if crops_pct[i] is not None else None for i in range(n)]
    grid["ndvi_mean"] = [round(ndvi_val[i], 3) if ndvi_val[i] is not None else None for i in range(n)]
    grid["temp_c"] = [round(temp_c[i], 1) if temp_c[i] is not None else None for i in range(n)]
    grid["poi_dist_km"] = poi_dist_km
    grid["ground_flood_hits_1km"] = ground["flood_hits_1km"]
    grid["ground_flood_dist_m"] = ground["flood_dist_m"]
    grid["ground_fire_km"] = ground["fire_dist_km"]
    grid["rain_mm"] = [round(rain_mm[i], 1) if rain_mm[i] is not None else None for i in range(n)]

    rationales = []
    for i in range(n):
        if excluded[i]:
            rationales.append(f"Excluded: {excl_reasons[i]}")
        else:
            parts = [f"Score={scores[i]:.3f}"]
            if slope_deg[i] is not None:
                parts.append(f"slope={slope_deg[i]:.1f}°")
            if poi_dist_km[i] is not None:
                parts.append(f"nearest_POI={poi_dist_km[i]:.1f}km")
            if forest_pct[i] is not None:
                parts.append(f"trees={forest_pct[i]:.0f}%")
            if rain_mm[i] is not None:
                parts.append(f"rain={rain_mm[i]:.1f}mm")
            rationales.append(", ".join(parts))
    grid["rationale"] = rationales

    # Export WGS84 GeoJSON, Top-5 CSV, and dark-mode PNG
    out_geojson = DECISION_DIR / f"DECISION_ZONES_{safe}_{archetype.upper()}.geojson"
    out_csv = DECISION_DIR / f"DECISION_TOP5_{safe}_{archetype.upper()}.csv"
    out_png = DECISION_DIR / f"DECISION_MAP_{safe}_{archetype.upper()}.png"
    out_json = DECISION_DIR / f"DECISION_{safe}_{archetype.upper()}_REPORT.json"

    grid_wgs = grid.to_crs("EPSG:4326").copy()
    cent_wgs = grid.geometry.centroid.to_crs("EPSG:4326")
    grid_wgs["centroid_lat"] = cent_wgs.y.round(5)
    grid_wgs["centroid_lon"] = cent_wgs.x.round(5)

    try:
        grid_wgs.to_file(out_geojson, driver="GeoJSON")
        saved_geojson = str(out_geojson)
    except (PermissionError, OSError):
        alt_gj = out_geojson.with_name(f"{out_geojson.stem}_latest.geojson")
        grid_wgs.to_file(alt_gj, driver="GeoJSON")
        saved_geojson = str(alt_gj)

    top5_df = (
        grid_wgs[~grid_wgs["excluded"]]
        .sort_values("rank")
        .head(5)
        .drop(columns=["geometry"])
    )
    # Enrich Top-3 ranked zones with real OSRM road distance (km) & drive time (min) to nearest POI
    if pois_gdf is not None and not pois_gdf.empty and not top5_df.empty:
        r_km, r_min, r_poi = [], [], []
        for idx_row, row in enumerate(top5_df.itertuples()):
            if idx_row < 3:
                dk, dm, pn = _osrm_drive_to_nearest_poi(row.centroid_lat, row.centroid_lon, pois_gdf)
            else:
                dk, dm, pn = None, None, None
            r_km.append(dk)
            r_min.append(dm)
            r_poi.append(pn)
        top5_df["road_km_to_nearest_poi"] = r_km
        top5_df["drive_min_to_nearest_poi"] = r_min
        top5_df["nearest_poi_name"] = r_poi
    top5_df.to_csv(out_csv, index=False, encoding="utf-8")

    # Render map highlighting Top-3 ranked zones
    fig, ax = plt.subplots(figsize=(10.0, 8.8), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    valid_g = grid_wgs[~grid_wgs["excluded"]]
    excl_g = grid_wgs[grid_wgs["excluded"]]
    if not valid_g.empty:
        valid_g.plot(column="priority_score", cmap="viridis", vmin=0.0, vmax=1.0, edgecolor="#1E293B", linewidth=0.4, ax=ax, legend=True,
                     legend_kwds={"label": "MCDA Priority Score (0–1)", "shrink": 0.72})
    if not excl_g.empty:
        excl_g.plot(color="#334155", edgecolor="#475569", linewidth=0.4, hatch="///", ax=ax, alpha=0.7)

    rank_colors = {1: "#FACC15", 2: "#06B6D4", 3: "#10B981"}
    for r_val, r_col in rank_colors.items():
        sub = grid_wgs[grid_wgs["rank"] == r_val]
        if not sub.empty:
            sub.boundary.plot(ax=ax, color=r_col, linewidth=2.6)
            cx, cy = sub.iloc[0]["centroid_lon"], sub.iloc[0]["centroid_lat"]
            ax.text(cx, cy, f"#{r_val}", color="#0B1120", fontsize=9, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", facecolor=r_col, edgecolor="#0B1120"))

    ax.set_title(
        f"Decision Intelligence: {cfg['title']} — {aoi_name}\n"
        f"{n} Zones · Excluded: {int(np.sum(excluded))} · Top-1 Sensitivity Robustness: {robustness_pct:.0f}%",
        color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.axis("off")
    handles = [
        mpatches.Patch(color="#FACC15", label="Rank #1 Site"),
        mpatches.Patch(color="#06B6D4", label="Rank #2 Site"),
        mpatches.Patch(color="#10B981", label="Rank #3 Site"),
        mpatches.Patch(color="#334155", label="Excluded (Constraints)"),
    ]
    ax.legend(handles=handles, loc="lower left", facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8.5)
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    evidence_used = [
        lbl for lbl, fp in (
            ("Dynamic World LULC", lulc_tif),
            ("SRTM DEM & Slope", dem_tif),
            ("CHIRPS Rainfall", rain_tif),
            ("AlphaEarth Change", ae_tif),
            ("Open Buildings Growth", ob_tif),
            ("Sentinel-1 SAR Flood", sar_tif),
            ("NDVI Vegetation", ndvi_tif),
            ("ERA5-Land Temperature", temp_tif),
            ("Bi-Temporal dNBR / ΔNDVI", dnbr_tif),
            ("OSM POIs", poi_geojson),
            ("Open Buildings 2.5D GeoJSON", bldg_geojson),
        ) if fp is not None
    ] + ground["layers_used"]

    top_recs = top5_df.to_dict(orient="records")
    action_briefs = []
    for rec in top_recs[:3]:
        zid = rec.get("zone_id", "—")
        rk = rec.get("rank", "—")
        sc = rec.get("priority_score", 0.0)
        if archetype == "facility_siting":
            dk = rec.get("road_km_to_nearest_poi")
            dm = rec.get("drive_min_to_nearest_poi")
            pn = rec.get("nearest_poi_name")
            acc = f"nearest facility `{pn}` is {dk} km ({dm} min drive)" if dk is not None else f"nearest POI gap {rec.get('poi_dist_km')} km"
            action_briefs.append(f"Rank #{rk} `{zid}` (score {sc:.3f}): Prioritize for new clinic/shelter siting — flat terrain (slope {rec.get('slope_deg')}°), {acc}.")
        elif archetype == "flood_priority":
            action_briefs.append(f"Rank #{rk} `{zid}` (score {sc:.3f}): Pre-position flood relief & drainage inspection — elev {rec.get('elev_m')} m, rain {rec.get('rain_mm')} mm, water {rec.get('water_pct')}%.")
        elif archetype == "agri_drought":
            action_briefs.append(f"Rank #{rk} `{zid}` (score {sc:.3f}): Dispatch irrigation/drought advisory — {rec.get('crops_pct')}% cropland, NDVI={rec.get('ndvi_mean')}, rain={rec.get('rain_mm')} mm, temp={rec.get('temp_c')}°C.")
        elif archetype == "forest_fire_risk":
            action_briefs.append(f"Rank #{rk} `{zid}` (score {sc:.3f}): Prioritize fire-line patrol & canopy monitoring — forest {rec.get('forest_pct')}%, temp {rec.get('temp_c')}°C, slope {rec.get('slope_deg')}°.")
        else:
            action_briefs.append(f"Rank #{rk} `{zid}` (score {sc:.3f}): Target for urban infrastructure zoning & utility planning (slope {rec.get('slope_deg')}°, trees {rec.get('forest_pct')}%).")

    rep = {
        "module": f"Spatial Decision Intelligence ({cfg['title']})",
        "archetype": archetype,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "crs": str(utm_crs),
        "total_zones": n,
        "feasible_zones": int(np.sum(~excluded)),
        "excluded_zones": int(np.sum(excluded)),
        "weights": weights,
        "evidence_layers_fused": evidence_used,
        "top1_sensitivity_robustness_pct": robustness_pct,
        "recommended_actions": action_briefs,
        "top_recommendations": top_recs,
        "outputs": {
            "geojson": saved_geojson,
            "top5_csv": str(out_csv),
            "quicklook_png": str(out_png),
            "report_json": str(out_json),
        },
    }
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
