from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rasterio_mask
import requests
from shapely import force_2d
from shapely.geometry import mapping

from agent import gee_agent


# ==========================================
# GEOSPATIAL FOUNDATION MODEL AGENT (AGENT #8)
#
# Live GEE-hosted Foundation Models:
#   1. Google AlphaEarth Foundations
#      (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL — 64-dim, 10 m, 2017–2025)
#   2. Google Open Buildings Temporal V1
#      (GOOGLE/Research/open-buildings-temporal/v1 — 2016–2023)
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent
OUTPUT_DIR = BASE_DIR / "outputs"
GFM_DIR = OUTPUT_DIR / "FOUNDATION_MODELS"
GFM_DIR.mkdir(parents=True, exist_ok=True)

ALPHAEARTH_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
ALPHAEARTH_YEARS = list(range(2017, 2026))
OPEN_BUILDINGS_COLLECTION = "GOOGLE/Research/open-buildings-temporal/v1"
OPEN_BUILDINGS_POLYGONS_COLLECTION = "GOOGLE/Research/open-buildings/v3/polygons"
OPEN_BUILDINGS_YEARS = list(range(2016, 2024))

NODATA_FLOAT = -9999.0
NODATA_UINT8 = 255

CLUSTER_COLORS = [
    "#10B981", "#38BDF8", "#F59E0B", "#E11D48", "#8B5CF6",
    "#14B8A6", "#F97316", "#84CC16", "#EC4899", "#64748B",
]


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def _clip_write_tif(tmp_tif, out_tif, aoi_gdf, target_crs, is_uint8=False, shift_minus_one=False, band_desc="VALUE"):
    aoi_proj = aoi_gdf.to_crs(target_crs).copy()
    aoi_proj["geometry"] = aoi_proj.geometry.apply(force_2d)
    shapes = [
        mapping(g) for g in aoi_proj.geometry
        if g is not None and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")
    ]
    with rasterio.open(tmp_tif) as src:
        nodata_fill = 0 if is_uint8 else np.nan
        arr, tform = rasterio_mask(src, shapes, crop=True, filled=True, nodata=nodata_fill)
        if is_uint8:
            raw = arr[0]
            if shift_minus_one:
                vals = np.where(raw >= 1, raw - 1, NODATA_UINT8).astype(np.uint8)
            else:
                vals = np.where(np.isfinite(raw), raw, NODATA_UINT8).astype(np.uint8)
            nodata_val = NODATA_UINT8
            dtype_str = "uint8"
        else:
            vals = np.where(np.isfinite(arr[0]), arr[0], NODATA_FLOAT).astype(np.float32)
            nodata_val = NODATA_FLOAT
            dtype_str = "float32"

        profile = src.profile.copy()
        profile.update(
            driver="GTiff", count=1, height=vals.shape[0], width=vals.shape[1],
            transform=tform, dtype=dtype_str, nodata=nodata_val, compress="deflate",
        )
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(vals, 1)
            dst.set_band_description(1, band_desc)
    tmp_tif.unlink(missing_ok=True)
    return vals


def _download_image(img, ee_geom, wgs84_gdf, out_tmp, native_scale=100, is_uint8=False, requested_scale=None):
    scale_m = gee_agent.choose_safe_scale(
        wgs84_gdf, native_scale=native_scale, num_bands=1, requested_scale=requested_scale
    )
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    export_img = img.toUint8() if is_uint8 else img.toFloat()
    last_err = None
    # Auto-coarsen scale if GEE hits server memory limit on 64-dim embeddings
    for attempt_scale in (scale_m, scale_m * 2, scale_m * 4):
        url = export_img.getDownloadURL({
            "region": ee_geom.bounds(),
            "scale": attempt_scale,
            "crs": target_crs,
            "format": "GEO_TIFF",
        })
        resp = requests.get(url, stream=True, timeout=300)
        if resp.status_code == 200:
            with open(out_tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            return attempt_scale, target_crs
        last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
        if resp.status_code != 400 or requested_scale is not None:
            break
    raise RuntimeError(f"GEE download failed: {last_err}")


def _get_alphaearth_year(ee, ee_geom, year):
    col = (
        ee.ImageCollection(ALPHAEARTH_COLLECTION)
        .filterBounds(ee_geom)
        .filter(ee.Filter.calendarRange(int(year), int(year), "year"))
    )
    if int(col.size().getInfo()) == 0:
        raise ValueError(f"No AlphaEarth embeddings found for year {year}.")
    return col.mosaic().clip(ee_geom)


# ==========================================
# 1. ALPHAEARTH EMBEDDING CHANGE DETECTION
# ==========================================

def run_alphaearth_change(
    aoi_gdf,
    aoi_name,
    year_start=2019,
    year_end=2025,
    hotspot_threshold=0.15,
    scale=None,
    project_id=None,
):
    """
    Zero-label landscape change detection using Google AlphaEarth Foundations
    64-dim annual embeddings: cosine distance = 1 - dot(emb_y1, emb_y2).
    """
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    emb1 = _get_alphaearth_year(ee, ee_geom, year_start)
    emb2 = _get_alphaearth_year(ee, ee_geom, year_end)

    # AlphaEarth embeddings are unit-length; dot product = cosine similarity
    cosine_sim = emb1.multiply(emb2).reduce(ee.Reducer.sum())
    change = ee.Image(1.0).subtract(cosine_sim).max(0.0).min(2.0).rename("change_score").clip(ee_geom)

    stats_raw = change.reduceRegion(
        reducer=ee.Reducer.mean()
        .combine(ee.Reducer.stdDev(), "", True)
        .combine(ee.Reducer.minMax(), "", True)
        .combine(ee.Reducer.percentile([50, 90, 95]), "", True),
        geometry=ee_geom,
        scale=100,
        maxPixels=1e12,
        bestEffort=True,
    ).getInfo()

    # Area of high-change hotspots (km2)
    area_img = ee.Image.pixelArea().divide(1e6)
    hotspot_area_raw = area_img.updateMask(change.gt(hotspot_threshold)).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=ee_geom, scale=100, maxPixels=1e12, bestEffort=True
    ).getInfo()
    total_area_raw = area_img.updateMask(change.gte(0)).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=ee_geom, scale=100, maxPixels=1e12, bestEffort=True
    ).getInfo()

    hotspot_km2 = round(float(hotspot_area_raw.get("area", 0.0) or 0.0), 3)
    total_km2 = round(float(total_area_raw.get("area", 0.0) or 0.0), 3)
    hotspot_pct = round((hotspot_km2 / total_km2 * 100.0) if total_km2 > 0 else 0.0, 2)

    out_tif = GFM_DIR / f"ALPHAEARTH_CHANGE_{safe}_{year_start}_{year_end}.tif"
    out_png = GFM_DIR / f"ALPHAEARTH_CHANGE_{safe}_{year_start}_{year_end}.png"
    tmp_tif = GFM_DIR / f"_tmp_ae_chg_{safe}.tif"

    scale_m, crs = _download_image(
        change, ee_geom, wgs84_gdf, tmp_tif, native_scale=10, is_uint8=False, requested_scale=scale
    )
    vals = _clip_write_tif(tmp_tif, out_tif, aoi_gdf, crs, is_uint8=False, band_desc="COSINE_CHANGE")

    # Render heatmap PNG
    masked = np.ma.masked_where((vals == NODATA_FLOAT) | (~np.isfinite(vals)), vals)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#0B1120")

    mean_c = round(float(stats_raw.get("change_score_mean", 0.0) or 0.0), 4)
    p95_c = round(float(stats_raw.get("change_score_p95", 0.0) or 0.0), 4)
    min_c = round(float(stats_raw.get("change_score_min", 0.0) or 0.0), 4)
    max_c = round(float(stats_raw.get("change_score_max", 0.0) or 0.0), 4)
    med_c = round(float(stats_raw.get("change_score_p50", 0.0) or 0.0), 4)

    fig, ax = plt.subplots(figsize=(10.5, 9), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=max(0.25, p95_c * 1.15))
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("AlphaEarth Cosine Distance (1 - cos_sim)", color="#E2E8F0")
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")
    ax.set_title(
        f"AlphaEarth Foundations Change Detection — {aoi_name} ({year_start} → {year_end})\n"
        f"Mean: {mean_c:.3f}  |  Hotspots (>{hotspot_threshold}): {hotspot_km2:,.1f} km² ({hotspot_pct:.1f}%)",
        color="#F8FAFC", fontsize=12, fontweight="bold", pad=12,
    )
    ax.axis("off")
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    rep = {
        "module": "AlphaEarth Foundations Change Detection",
        "model": ALPHAEARTH_COLLECTION,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "year_start": int(year_start),
        "year_end": int(year_end),
        "hotspot_threshold": float(hotspot_threshold),
        "scale_meters": scale_m,
        "crs": crs,
        "statistics": {
            "mean": mean_c,
            "median": med_c,
            "p95": p95_c,
            "min": min_c,
            "max": max_c,
            "total_area_km2": total_km2,
            "hotspot_area_km2": hotspot_km2,
            "hotspot_percentage": hotspot_pct,
        },
        "outputs": {"geotiff": str(out_tif), "quicklook_png": str(out_png)},
    }
    (GFM_DIR / f"ALPHAEARTH_CHANGE_{safe}_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    (GFM_DIR / "GFM_LATEST_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    return rep


# ==========================================
# 2. ALPHAEARTH ZERO-LABEL K-MEANS CLUSTERING
# ==========================================

def run_alphaearth_clustering(
    aoi_gdf,
    aoi_name,
    year=2025,
    n_clusters=6,
    scale=None,
    project_id=None,
):
    """
    Unsupervised zero-label land-zone clustering on 64-dim AlphaEarth embeddings
    using GEE wekaKMeans.
    """
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    emb = _get_alphaearth_year(ee, ee_geom, year)
    training = emb.sample(region=ee_geom, scale=150, numPixels=1500, seed=42)
    clusterer = ee.Clusterer.wekaKMeans(int(n_clusters)).train(training)
    clustered = emb.cluster(clusterer).rename("cluster").clip(ee_geom).toUint8()

    # Exact area per cluster on GEE
    area_img = ee.Image.pixelArea().divide(1e6).addBands(clustered)
    grouped = area_img.reduceRegion(
        reducer=ee.Reducer.sum().group(groupField=1, groupName="cluster_id"),
        geometry=ee_geom, scale=100, maxPixels=1e12, bestEffort=True,
    ).getInfo()

    groups = grouped.get("groups", []) if isinstance(grouped, dict) else []
    area_map = {int(g["cluster_id"]): float(g["sum"]) for g in groups if "cluster_id" in g}
    total_km2 = sum(area_map.values())
    rows = []
    for cid in range(int(n_clusters)):
        km2 = area_map.get(cid, 0.0)
        pct = (km2 / total_km2 * 100.0) if total_km2 > 0 else 0.0
        rows.append({
            "cluster_id": cid,
            "label": f"Zone {cid + 1}",
            "color": CLUSTER_COLORS[cid % len(CLUSTER_COLORS)],
            "area_km2": round(km2, 3),
            "percentage": round(pct, 2),
        })
    rows.sort(key=lambda r: r["area_km2"], reverse=True)

    # Shift +1 before export so Cluster 0 is NEVER confused with nodata=0!
    dl_img = clustered.add(1).unmask(0).toUint8()
    out_tif = GFM_DIR / f"ALPHAEARTH_CLUSTERS_{safe}_{year}.tif"
    out_png = GFM_DIR / f"ALPHAEARTH_CLUSTERS_{safe}_{year}.png"
    out_csv = GFM_DIR / f"ALPHAEARTH_CLUSTERS_{safe}_{year}.csv"
    tmp_tif = GFM_DIR / f"_tmp_ae_cl_{safe}.tif"

    scale_m, crs = _download_image(
        dl_img, ee_geom, wgs84_gdf, tmp_tif, native_scale=10, is_uint8=True, requested_scale=scale
    )
    vals = _clip_write_tif(
        tmp_tif, out_tif, aoi_gdf, crs, is_uint8=True, shift_minus_one=True, band_desc="AE_CLUSTER"
    )

    masked = np.ma.masked_where((vals == NODATA_UINT8) | (vals >= n_clusters), vals)
    cmap = mcolors.ListedColormap(CLUSTER_COLORS[: int(n_clusters)])
    cmap.set_bad(color="#0B1120")
    norm = mcolors.BoundaryNorm(np.arange(-0.5, n_clusters + 0.5, 1.0), cmap.N)

    fig, ax = plt.subplots(figsize=(11, 9), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(
        f"AlphaEarth Zero-Label Clustering ({n_clusters} Zones) — {aoi_name} ({year})\n"
        f"64-dim Foundation Model Embeddings · Total: {total_km2:,.1f} km²",
        color="#F8FAFC", fontsize=12, fontweight="bold", pad=12,
    )
    ax.axis("off")

    handles = [
        mpatches.Patch(color=r["color"], label=f"{r['label']} ({r['percentage']:.1f}% · {r['area_km2']:,.1f} km²)")
        for r in rows if r["percentage"] > 0
    ]
    ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
        facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=9,
    )
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")

    rep = {
        "module": "AlphaEarth Zero-Label Clustering",
        "model": ALPHAEARTH_COLLECTION,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "year": int(year),
        "n_clusters": int(n_clusters),
        "scale_meters": scale_m,
        "crs": crs,
        "total_area_km2": round(total_km2, 3),
        "clusters": rows,
        "outputs": {"geotiff": str(out_tif), "quicklook_png": str(out_png), "summary_csv": str(out_csv)},
    }
    (GFM_DIR / f"ALPHAEARTH_CLUSTERS_{safe}_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    (GFM_DIR / "GFM_LATEST_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    return rep


# ==========================================
# 3. GOOGLE OPEN BUILDINGS TEMPORAL GROWTH
# ==========================================

def _safe_write_json_file(target_path, payload):
    """Write JSON/GeoJSON safely; if locked by QGIS on Windows, fall back to *_latest.*."""
    text = json.dumps(payload)
    try:
        Path(target_path).write_text(text, encoding="utf-8")
        return str(target_path)
    except (PermissionError, OSError):
        alt = Path(target_path).with_name(f"{Path(target_path).stem}_latest{Path(target_path).suffix}")
        alt.write_text(text, encoding="utf-8")
        return str(alt)


def export_open_buildings_geojson(
    aoi_gdf,
    aoi_name,
    max_features=2000,
    min_confidence=0.65,
    focus_radius_m=1500,
    height_year=2023,
    include_heights=True,
    project_id=None,
):
    """
    Export 2.5D building footprint polygons as a WGS84 GeoJSON file by joining:
      - Google Open Buildings V3 Polygons (geometry, area_in_meters, confidence, full_plus_code)
      - Google Open Buildings Temporal V1 (building_height in meters, building_presence)

    - Small AOIs (<= 25 km2, e.g. user-entered/drawn QGIS polygon or uploaded shapefile):
      exports directly inside the exact user AOI.
    - Large AOIs (> 25 km2, e.g. full district): queries a `focus_radius_m` buffer around
      the AOI centroid so synchronous GEE export stays fast and avoids memory/size limits.
    """
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    try:
        proj_crs = wgs84_gdf.estimate_utm_crs()
        area_km2 = float(wgs84_gdf.to_crs(proj_crs).geometry.area.sum() / 1e6)
    except Exception:
        area_km2 = 0.0

    if area_km2 > 25.0:
        query_geom = ee_geom.centroid(100).buffer(int(focus_radius_m))
        scope = f"centroid_sample_{int(focus_radius_m)}m"
    else:
        query_geom = ee_geom
        scope = "full_aoi"

    fc = (
        ee.FeatureCollection(OPEN_BUILDINGS_POLYGONS_COLLECTION)
        .filterBounds(query_geom)
        .filter(ee.Filter.gte("confidence", float(min_confidence)))
        .select(["area_in_meters", "confidence", "full_plus_code"])
    )

    total_in_region = int(fc.size().getInfo())
    # If centroid sample on a large rural district is sparse, expand radius once
    if total_in_region < 25 and area_km2 > 25.0:
        wider = int(focus_radius_m * 3)
        query_geom = ee_geom.centroid(100).buffer(wider)
        fc = (
            ee.FeatureCollection(OPEN_BUILDINGS_POLYGONS_COLLECTION)
            .filterBounds(query_geom)
            .filter(ee.Filter.gte("confidence", float(min_confidence)))
            .select(["area_in_meters", "confidence", "full_plus_code"])
        )
        total_in_region = int(fc.size().getInfo())
        scope = f"centroid_sample_{wider}m"

    limited = fc.sort("confidence", False).limit(int(max_features))

    # Join 2.5D building_height (m) & building_presence from Open Buildings Temporal V1
    height_joined = False
    target_fc = limited
    if include_heights:
        try:
            t_col = (
                ee.ImageCollection(OPEN_BUILDINGS_COLLECTION)
                .filterBounds(query_geom)
                .filter(ee.Filter.calendarRange(int(height_year), int(height_year), "year"))
            )
            if int(t_col.size().getInfo()) > 0:
                h_img = t_col.mosaic().select(["building_height", "building_presence"])
                target_fc = h_img.reduceRegions(
                    collection=limited,
                    reducer=ee.Reducer.mean(),
                    scale=4,
                    tileScale=2,
                )
                height_joined = True
        except Exception:
            target_fc = limited
            height_joined = False

    geojson_dict = None
    try:
        url = target_fc.getDownloadURL(filetype="geojson")
        resp = requests.get(url, timeout=180)
        if resp.status_code == 200:
            geojson_dict = resp.json()
    except Exception:
        geojson_dict = None

    if geojson_dict is None:
        try:
            geojson_dict = target_fc.getInfo()
        except Exception:
            # Fallback to V3-only polygons if 2.5D reduceRegions hits memory on dense urban AOI
            height_joined = False
            geojson_dict = limited.getInfo()

    features = geojson_dict.get("features", []) if isinstance(geojson_dict, dict) else []
    heights = []
    for f in features:
        props = f.get("properties") or {}
        if props.get("building_height") is not None:
            h_val = round(float(props["building_height"]), 2)
            props["building_height_m"] = h_val
            props["estimated_floors"] = max(1, int(round(h_val / 3.0))) if h_val >= 2.0 else 1
            heights.append(h_val)
        if props.get("building_presence") is not None:
            props["building_presence"] = round(float(props["building_presence"]), 3)
        f["properties"] = props

    total_area_m2 = round(
        sum(float((f.get("properties") or {}).get("area_in_meters") or 0.0) for f in features), 2
    )
    out_geojson = GFM_DIR / f"BUILDING_FOOTPRINTS_2_5D_{safe}.geojson"
    saved_path = _safe_write_json_file(out_geojson, {
        "type": "FeatureCollection",
        "name": f"BUILDING_FOOTPRINTS_2_5D_{safe}",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    })

    return {
        "collection": f"{OPEN_BUILDINGS_POLYGONS_COLLECTION} + {OPEN_BUILDINGS_COLLECTION}" if height_joined else OPEN_BUILDINGS_POLYGONS_COLLECTION,
        "is_2_5d": height_joined,
        "height_year": int(height_year) if height_joined else None,
        "scope": scope,
        "min_confidence": float(min_confidence),
        "total_in_query_region": total_in_region,
        "exported_count": len(features),
        "total_footprint_area_m2": total_area_m2,
        "mean_height_m": round(float(np.mean(heights)), 2) if heights else None,
        "max_height_m": round(float(np.max(heights)), 2) if heights else None,
        "capped": total_in_region > len(features),
        "geojson_path": saved_path,
    }


def run_open_buildings_analysis(
    aoi_gdf,
    aoi_name,
    year_start=2016,
    year_end=2023,
    scale=None,
    project_id=None,
):
    """
    Estimate urban building footprint density, mean/max building height (m),
    and building presence growth using Google Open Buildings Temporal V1.
    """
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    def _get_year(y):
        c = (
            ee.ImageCollection(OPEN_BUILDINGS_COLLECTION)
            .filterBounds(ee_geom)
            .filter(ee.Filter.calendarRange(int(y), int(y), "year"))
        )
        if int(c.size().getInfo()) == 0:
            raise ValueError(f"No Open Buildings Temporal data for year {y}.")
        return c.mosaic().clip(ee_geom)

    im1 = _get_year(year_start)
    im2 = _get_year(year_end)

    # building_fractional_count is per pixel (4 m native = 16 m2); estimate total count safely
    area_m2 = float(ee.Image.pixelArea().reduceRegion(
        ee.Reducer.sum(), ee_geom, scale=100, maxPixels=1e12, bestEffort=True
    ).getInfo().get("area", 0.0) or 0.0)

    def _ob_stats(img):
        s = img.select(["building_presence", "building_height", "building_fractional_count"]).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=ee_geom, scale=100, maxPixels=1e12, bestEffort=True,
        ).getInfo()
        h_max = img.select("building_height").reduceRegion(
            reducer=ee.Reducer.max(),
            geometry=ee_geom, scale=100, maxPixels=1e12, bestEffort=True,
        ).getInfo()
        frac_mean = float(s.get("building_fractional_count", 0.0) or 0.0)
        est_count = int(round(frac_mean * (area_m2 / 16.0)))
        built_km2 = round(float(s.get("building_presence", 0.0) or 0.0) * (area_m2 / 1e6), 3)
        return {
            "mean_presence": round(float(s.get("building_presence", 0.0) or 0.0), 5),
            "built_footprint_km2": built_km2,
            "mean_height_m": round(float(s.get("building_height", 0.0) or 0.0), 2),
            "max_height_m": round(float(h_max.get("building_height", 0.0) or 0.0), 1),
            "estimated_buildings": est_count,
        }

    st1 = _ob_stats(im1)
    st2 = _ob_stats(im2)
    growth_count = st2["estimated_buildings"] - st1["estimated_buildings"]
    growth_pct = round(
        (growth_count / st1["estimated_buildings"] * 100.0) if st1["estimated_buildings"] > 0 else 0.0, 2
    )

    presence_diff = im2.select("building_presence").subtract(im1.select("building_presence")).rename("growth").clip(ee_geom)
    out_tif = GFM_DIR / f"OPEN_BUILDINGS_GROWTH_{safe}_{year_start}_{year_end}.tif"
    out_png = GFM_DIR / f"OPEN_BUILDINGS_GROWTH_{safe}_{year_start}_{year_end}.png"
    tmp_tif = GFM_DIR / f"_tmp_ob_{safe}.tif"

    scale_m, crs = _download_image(
        presence_diff, ee_geom, wgs84_gdf, tmp_tif, native_scale=10, is_uint8=False, requested_scale=scale
    )
    vals = _clip_write_tif(tmp_tif, out_tif, aoi_gdf, crs, is_uint8=False, band_desc="BUILDING_PRESENCE_DIFF")

    masked = np.ma.masked_where((vals == NODATA_FLOAT) | (~np.isfinite(vals)), vals)
    cmap = plt.get_cmap("RdYlBu_r").copy()
    cmap.set_bad(color="#0B1120")

    fig, ax = plt.subplots(figsize=(10.5, 9), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    im = ax.imshow(masked, cmap=cmap, vmin=-0.1, vmax=0.3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label(f"Building Presence Change ({year_start} → {year_end})", color="#E2E8F0")
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")
    ax.set_title(
        f"Google Open Buildings Growth — {aoi_name} ({year_start} → {year_end})\n"
        f"Est. Footprint: {st1['built_footprint_km2']:.2f} → {st2['built_footprint_km2']:.2f} km²  |  "
        f"Max Height: {st2['max_height_m']:.1f} m",
        color="#F8FAFC", fontsize=12, fontweight="bold", pad=12,
    )
    ax.axis("off")
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    # Export vector building footprint polygons (GeoJSON) from Open Buildings V3
    footprints_info = None
    outputs_map = {"geotiff": str(out_tif), "quicklook_png": str(out_png)}
    try:
        footprints_info = export_open_buildings_geojson(
            aoi_gdf, aoi_name, max_features=3000, min_confidence=0.65, project_id=project_id
        )
        if footprints_info and footprints_info.get("geojson_path"):
            outputs_map["footprints_geojson"] = footprints_info["geojson_path"]
    except Exception as fp_err:
        footprints_info = {"error": str(fp_err)}

    rep = {
        "module": "Google Open Buildings Temporal",
        "model": OPEN_BUILDINGS_COLLECTION,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "year_start": int(year_start),
        "year_end": int(year_end),
        "scale_meters": scale_m,
        "crs": crs,
        "area_km2": round(area_m2 / 1e6, 2),
        "stats_start": st1,
        "stats_end": st2,
        "building_growth_pct": growth_pct,
        "footprints_geojson_info": footprints_info,
        "outputs": outputs_map,
    }
    (GFM_DIR / f"OPEN_BUILDINGS_{safe}_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    (GFM_DIR / "GFM_LATEST_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    return rep
