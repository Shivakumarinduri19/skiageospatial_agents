from pathlib import Path
from datetime import date, timedelta
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.mask import mask as rasterio_mask
import requests
from shapely import force_2d
from shapely.geometry import mapping

from agent import gee_agent


# ==========================================
# CLIMATE & TERRAIN AGENT (VIA GEE)
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent
OUTPUT_DIR = BASE_DIR / "outputs"
CLIMATE_DIR = OUTPUT_DIR / "CLIMATE_TERRAIN"
CLIMATE_DIR.mkdir(parents=True, exist_ok=True)

NODATA_FLOAT = -9999.0


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def _download_single_band(ee, img, ee_geom, wgs84_gdf, aoi_gdf, out_tif, scale_hint=90, band_desc="VALUE"):
    chosen_scale = gee_agent.choose_safe_scale(
        wgs84_gdf, native_scale=scale_hint, num_bands=1, requested_scale=None
    )
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    url = img.toFloat().getDownloadURL({
        "region": ee_geom.bounds(),
        "scale": chosen_scale,
        "crs": target_crs,
        "format": "GEO_TIFF",
    })

    tmp = out_tif.with_name(f"_tmp_{out_tif.name}")
    resp = requests.get(url, stream=True, timeout=240)
    resp.raise_for_status()
    with open(tmp, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    aoi_proj = aoi_gdf.to_crs(target_crs).copy()
    aoi_proj["geometry"] = aoi_proj.geometry.apply(force_2d)
    shapes = [
        mapping(g) for g in aoi_proj.geometry
        if g is not None and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")
    ]
    with rasterio.open(tmp) as src:
        arr, tform = rasterio_mask(src, shapes, crop=True, filled=True, nodata=np.nan)
        vals = np.where(np.isfinite(arr[0]), arr[0], NODATA_FLOAT).astype(np.float32)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff", count=1, height=vals.shape[0], width=vals.shape[1],
            transform=tform, dtype="float32", nodata=NODATA_FLOAT, compress="deflate",
        )
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(vals, 1)
            dst.set_band_description(1, band_desc)
    tmp.unlink(missing_ok=True)
    return chosen_scale, target_crs


def _render_map(tif_path, out_png, title, unit_label, cmap_name):
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
    masked = np.ma.masked_where((arr == NODATA_FLOAT) | (~np.isfinite(arr)), arr)
    valid = masked.compressed()
    vmin = float(np.percentile(valid, 2)) if valid.size else 0.0
    vmax = float(np.percentile(valid, 98)) if valid.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#0f172a")

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label(unit_label, fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.axis("off")
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_terrain_analysis(aoi_gdf, aoi_name, project_id=None):
    """SRTM 30 m DEM elevation & slope analysis for any AOI via GEE."""
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    dem = ee.Image("USGS/SRTMGL1_003").select("elevation").clip(ee_geom)
    slope = ee.Terrain.slope(dem).rename("slope")

    elev_stats = dem.reduceRegion(
        reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True).combine(ee.Reducer.stdDev(), "", True),
        geometry=ee_geom, scale=90, maxPixels=1e12, bestEffort=True,
    ).getInfo()
    slope_stats = slope.reduceRegion(
        reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True),
        geometry=ee_geom, scale=90, maxPixels=1e12, bestEffort=True,
    ).getInfo()

    elev_tif = CLIMATE_DIR / f"DEM_{safe}_SRTM.tif"
    elev_png = CLIMATE_DIR / f"DEM_{safe}_SRTM.png"
    scale_m, crs = _download_single_band(ee, dem, ee_geom, wgs84_gdf, aoi_gdf, elev_tif, scale_hint=90, band_desc="ELEVATION_M")

    e_min = round(float(elev_stats.get("elevation_min", 0.0) or 0.0), 1)
    e_mean = round(float(elev_stats.get("elevation_mean", 0.0) or 0.0), 1)
    e_max = round(float(elev_stats.get("elevation_max", 0.0) or 0.0), 1)
    e_std = round(float(elev_stats.get("elevation_stdDev", 0.0) or 0.0), 1)
    s_mean = round(float(slope_stats.get("slope_mean", 0.0) or 0.0), 2)
    s_max = round(float(slope_stats.get("slope_max", 0.0) or 0.0), 2)

    _render_map(
        elev_tif, elev_png,
        f"SRTM DEM Elevation — {aoi_name}\nMin: {e_min:.0f} m  |  Mean: {e_mean:.0f} m  |  Max: {e_max:.0f} m  |  Mean Slope: {s_mean:.1f}°",
        "Elevation (m)", "terrain",
    )

    rep = {
        "module": "Terrain Analysis (SRTM DEM)",
        "dataset": "USGS/SRTMGL1_003",
        "aoi_name": aoi_name,
        "crs": crs,
        "scale_meters": scale_m,
        "elevation_min_m": e_min,
        "elevation_mean_m": e_mean,
        "elevation_max_m": e_max,
        "elevation_std_m": e_std,
        "slope_mean_deg": s_mean,
        "slope_max_deg": s_max,
        "outputs": {"geotiff": str(elev_tif), "quicklook_png": str(elev_png)},
        "status": "SUCCESS",
    }
    (CLIMATE_DIR / f"DEM_{safe}_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    return rep


def run_rainfall_analysis(aoi_gdf, aoi_name, start_date=None, end_date=None, project_id=None):
    """CHIRPS daily rainfall total, mean daily, and IMD rainy days (>=2.5mm) via GEE."""
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    if not end_date:
        end_date = date.today().isoformat()
    if not start_date:
        start_date = (date.today() - timedelta(days=90)).isoformat()

    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)
    col = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(ee_geom)
        .filterDate(start_date, end_date)
        .select("precipitation")
    )
    days = int(col.size().getInfo())
    if days == 0:
        raise ValueError(f"No CHIRPS rainfall data found for {start_date} to {end_date}.")

    total_img = col.sum().clip(ee_geom).rename("total_mm")
    stats = total_img.reduceRegion(
        reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True),
        geometry=ee_geom, scale=5566, maxPixels=1e11, bestEffort=True,
    ).getInfo()

    rain_tif = CLIMATE_DIR / f"RAINFALL_{safe}_CHIRPS.tif"
    rain_png = CLIMATE_DIR / f"RAINFALL_{safe}_CHIRPS.png"
    scale_m, crs = _download_single_band(ee, total_img, ee_geom, wgs84_gdf, aoi_gdf, rain_tif, scale_hint=2000, band_desc="RAINFALL_MM")

    r_min = round(float(stats.get("total_mm_min", 0.0) or 0.0), 1)
    r_mean = round(float(stats.get("total_mm_mean", 0.0) or 0.0), 1)
    r_max = round(float(stats.get("total_mm_max", 0.0) or 0.0), 1)
    mean_daily = round(r_mean / days, 2) if days else 0.0

    _render_map(
        rain_tif, rain_png,
        f"CHIRPS Total Rainfall — {aoi_name} ({start_date} to {end_date})\nMean: {r_mean:.1f} mm  |  Range: {r_min:.1f}–{r_max:.1f} mm  |  Days: {days}",
        "Total Rainfall (mm)", "YlGnBu",
    )

    rep = {
        "module": "Rainfall Analysis (CHIRPS)",
        "dataset": "UCSB-CHG/CHIRPS/DAILY",
        "aoi_name": aoi_name,
        "date_range": {"start": start_date, "end": end_date},
        "days_count": days,
        "crs": crs,
        "scale_meters": scale_m,
        "rainfall_total_min_mm": r_min,
        "rainfall_total_mean_mm": r_mean,
        "rainfall_total_max_mm": r_max,
        "rainfall_mean_daily_mm": mean_daily,
        "outputs": {"geotiff": str(rain_tif), "quicklook_png": str(rain_png)},
        "status": "SUCCESS",
    }
    (CLIMATE_DIR / f"RAINFALL_{safe}_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    return rep


def run_temperature_analysis(aoi_gdf, aoi_name, start_date=None, end_date=None, project_id=None):
    """ERA5-Land daily 2m air temperature (C) summary via GEE."""
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    if not end_date:
        end_date = (date.today() - timedelta(days=5)).isoformat()
    if not start_date:
        start_date = (date.today() - timedelta(days=95)).isoformat()

    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)
    col = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(ee_geom)
        .filterDate(start_date, end_date)
        .select(["temperature_2m", "temperature_2m_max", "temperature_2m_min"])
    )
    days = int(col.size().getInfo())
    if days == 0:
        raise ValueError(f"No ERA5-Land temperature data found for {start_date} to {end_date}.")

    mean_t = col.select("temperature_2m").mean().subtract(273.15).clip(ee_geom).rename("temp_c")
    max_t = col.select("temperature_2m_max").max().subtract(273.15).clip(ee_geom)
    min_t = col.select("temperature_2m_min").min().subtract(273.15).clip(ee_geom)

    s_mean = mean_t.reduceRegion(ee.Reducer.mean(), ee_geom, scale=11132, maxPixels=1e11, bestEffort=True).getInfo()
    s_max = max_t.reduceRegion(ee.Reducer.max(), ee_geom, scale=11132, maxPixels=1e11, bestEffort=True).getInfo()
    s_min = min_t.reduceRegion(ee.Reducer.min(), ee_geom, scale=11132, maxPixels=1e11, bestEffort=True).getInfo()

    t_mean = round(float(s_mean.get("temp_c", 0.0) or 0.0), 2)
    t_max = round(float(s_max.get("temperature_2m_max", 0.0) or 0.0), 2)
    t_min = round(float(s_min.get("temperature_2m_min", 0.0) or 0.0), 2)

    temp_tif = CLIMATE_DIR / f"TEMP_{safe}_ERA5.tif"
    temp_png = CLIMATE_DIR / f"TEMP_{safe}_ERA5.png"
    scale_m, crs = _download_single_band(ee, mean_t, ee_geom, wgs84_gdf, aoi_gdf, temp_tif, scale_hint=2500, band_desc="TEMP_MEAN_C")

    _render_map(
        temp_tif, temp_png,
        f"ERA5-Land Mean 2m Temperature — {aoi_name}\nMean: {t_mean:.1f}°C  |  Min: {t_min:.1f}°C  |  Max: {t_max:.1f}°C  |  Days: {days}",
        "Mean Temperature (°C)", "RdYlBu_r",
    )

    rep = {
        "module": "Temperature Analysis (ERA5-Land)",
        "dataset": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "aoi_name": aoi_name,
        "date_range": {"start": start_date, "end": end_date},
        "days_count": days,
        "crs": crs,
        "scale_meters": scale_m,
        "temp_mean_c": t_mean,
        "temp_min_c": t_min,
        "temp_max_c": t_max,
        "outputs": {"geotiff": str(temp_tif), "quicklook_png": str(temp_png)},
        "status": "SUCCESS",
    }
    (CLIMATE_DIR / f"TEMP_{safe}_REPORT.json").write_text(json.dumps(rep, indent=4), encoding="utf-8")
    return rep
