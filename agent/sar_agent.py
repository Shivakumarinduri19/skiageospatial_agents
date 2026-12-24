"""
All-Weather Sentinel-1 SAR Flood & Surface Water Agent.

Uses COPERNICUS/S1_GRD (VV polarization, Interferometric Wide Swath) in GEE
to detect surface water and flood inundation even under 100% monsoon cloud cover:
  - Baseline water/flood mask: VV < -16.0 dB
  - Bi-temporal flood anomaly (optional pre vs post): (VV_pre - VV_post) > 2.5 dB & VV_post < -14.5 dB
Exports GeoTIFF, dark-mode PNG, and JSON report with area statistics.
"""

from pathlib import Path
from datetime import datetime, timedelta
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

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs" / "SAR"
OUT_DIR.mkdir(parents=True, exist_ok=True)

S1_COLLECTION = "COPERNICUS/S1_GRD"
NODATA_FLOAT = -9999.0


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def extract_sar_request(prompt):
    text = str(prompt or "").lower()
    if re.search(r"\b(sar|sentinel-?1|radar|flood\s+map|inundation|monsoon\s+flood|all-?weather\s+water)\b", text):
        return True
    return False


def run_sar_flood_analysis(
    aoi_gdf,
    aoi_name,
    lookback_days=60,
    vv_water_threshold_db=-16.0,
    scale=None,
    project_id=None,
):
    """
    Run cloud-free Sentinel-1 SAR (VV dB) surface water & flood-prone mapping over `aoi_gdf`.
    """
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    end_dt = datetime.utcnow().date()
    start_dt = end_dt - timedelta(days=int(lookback_days))
    base_start = start_dt - timedelta(days=180)

    def _s1_vv(d1, d2):
        return (
            ee.ImageCollection(S1_COLLECTION)
            .filterBounds(ee_geom)
            .filterDate(d1.isoformat(), d2.isoformat())
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .select("VV")
        )

    post_col = _s1_vv(start_dt, end_dt)
    n_post = int(post_col.size().getInfo())
    if n_post == 0:
        start_dt = end_dt - timedelta(days=180)
        post_col = _s1_vv(start_dt, end_dt)
        n_post = int(post_col.size().getInfo())
    if n_post == 0:
        raise ValueError(f"No Sentinel-1 GRD VV scenes found for {aoi_name}.")

    vv_post = post_col.median().clip(ee_geom).rename("VV_dB")

    # Compare against dry-season / 6-month prior baseline if available
    pre_col = _s1_vv(base_start, start_dt)
    n_pre = int(pre_col.size().getInfo())
    if n_pre > 0:
        vv_pre = pre_col.median().clip(ee_geom)
        vv_drop = vv_pre.subtract(vv_post)
        flood_mask = vv_post.lt(vv_water_threshold_db).Or(
            vv_drop.gt(2.5).And(vv_post.lt(-14.0))
        )
    else:
        flood_mask = vv_post.lt(vv_water_threshold_db)

    area_img = ee.Image.pixelArea().divide(1e6)
    tot_km2 = float(area_img.updateMask(vv_post.mask()).reduceRegion(
        ee.Reducer.sum(), ee_geom, scale=100, maxPixels=1e12, bestEffort=True
    ).getInfo().get("area", 0.0) or 0.0)
    wet_km2 = float(area_img.updateMask(flood_mask).reduceRegion(
        ee.Reducer.sum(), ee_geom, scale=100, maxPixels=1e12, bestEffort=True
    ).getInfo().get("area", 0.0) or 0.0)
    wet_pct = round((wet_km2 / tot_km2 * 100.0) if tot_km2 > 0 else 0.0, 2)

    base_scale = gee_agent.choose_safe_scale(wgs84_gdf, native_scale=20, num_bands=1, requested_scale=scale)
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    out_tif = OUT_DIR / f"SAR_FLOOD_{safe}.tif"
    out_png = OUT_DIR / f"SAR_FLOOD_{safe}.png"
    out_json = OUT_DIR / f"SAR_FLOOD_{safe}_REPORT.json"
    tmp_tif = OUT_DIR / f"_tmp_sar_{safe}.tif"

    used_scale = base_scale
    last_err = None
    downloaded = False
    export_img = vv_post.toFloat()
    for attempt in (base_scale, base_scale * 2, base_scale * 4):
        url = export_img.getDownloadURL({
            "region": ee_geom.bounds(),
            "scale": attempt,
            "crs": target_crs,
            "format": "GEO_TIFF",
        })
        resp = requests.get(url, stream=True, timeout=300)
        if resp.status_code == 200:
            with open(tmp_tif, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            used_scale = attempt
            downloaded = True
            break
        last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
        if resp.status_code != 400 or scale is not None:
            break
    if not downloaded:
        raise RuntimeError(f"GEE Sentinel-1 SAR download failed: {last_err}")

    aoi_proj = aoi_gdf.to_crs(target_crs).copy()
    aoi_proj["geometry"] = aoi_proj.geometry.apply(force_2d)
    shapes = [mapping(g) for g in aoi_proj.geometry if g is not None and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")]

    with rasterio.open(tmp_tif) as src:
        arr, tform = rasterio_mask(src, shapes, crop=True, filled=True, nodata=np.nan)
        vals = np.where(np.isfinite(arr[0]), arr[0], NODATA_FLOAT).astype(np.float32)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff", count=1, height=vals.shape[0], width=vals.shape[1],
            transform=tform, dtype="float32", nodata=NODATA_FLOAT, compress="deflate",
        )
        try:
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(vals, 1)
                dst.set_band_description(1, "S1_VV_DB")
            saved_tif = str(out_tif)
        except (PermissionError, OSError):
            alt_tif = out_tif.with_name(f"{out_tif.stem}_latest.tif")
            with rasterio.open(alt_tif, "w", **profile) as dst:
                dst.write(vals, 1)
                dst.set_band_description(1, "S1_VV_DB")
            saved_tif = str(alt_tif)
    tmp_tif.unlink(missing_ok=True)

    valid = vals[(vals != NODATA_FLOAT) & np.isfinite(vals)]
    masked = np.ma.masked_where((vals == NODATA_FLOAT) | (~np.isfinite(vals)), vals)
    cmap = plt.get_cmap("YlGnBu_r").copy()
    cmap.set_bad(color="#0B1120")

    fig, ax = plt.subplots(figsize=(10.5, 8.8), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    im = ax.imshow(masked, cmap=cmap, vmin=-22.0, vmax=-4.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Sentinel-1 VV Backscatter (dB · Darker Blue = Water/Flood)", color="#E2E8F0")
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")
    ax.set_title(
        f"All-Weather Sentinel-1 SAR Water & Flood Map — {aoi_name}\n"
        f"{start_dt.isoformat()} → {end_dt.isoformat()} · Water/Inundated (<{vv_water_threshold_db} dB): {wet_km2:,.2f} km² ({wet_pct:.2f}%)",
        color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.axis("off")
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    rep = {
        "module": "All-Weather Sentinel-1 SAR Flood & Water",
        "collection": S1_COLLECTION,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "date_range": {"start": start_dt.isoformat(), "end": end_dt.isoformat()},
        "scenes_post": n_post,
        "scenes_pre_baseline": n_pre,
        "scale_meters": used_scale,
        "crs": target_crs,
        "vv_water_threshold_db": float(vv_water_threshold_db),
        "statistics": {
            "vv_mean_db": round(float(np.mean(valid)), 2) if valid.size else 0.0,
            "vv_min_db": round(float(np.min(valid)), 2) if valid.size else 0.0,
            "vv_max_db": round(float(np.max(valid)), 2) if valid.size else 0.0,
            "total_area_km2": round(tot_km2, 2),
            "water_or_flood_km2": round(wet_km2, 2),
            "water_or_flood_pct": wet_pct,
        },
        "outputs": {"geotiff": saved_tif, "quicklook_png": str(out_png), "report_json": str(out_json)},
    }
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
