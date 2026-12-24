"""
Bi-Temporal Spectral Index Change Agent (Lossless Float32).

Inspired by OpenEarthAgent's ComputeIndexChange_worker.py, upgraded to:
  - Use COPERNICUS/S2_SR_HARMONIZED (replaces deprecated S2_SR)
  - Preserve lossless float32 precision (avoids uint8 [-1,1] -> [1,255] quantization loss)
  - Support ΔNDVI, ΔNDBI, ΔNDWI, and USGS-standard dNBR (NBR_pre - NBR_post)
  - Auto-coarsen scale (1x -> 2x -> 4x) on GEE HTTP 400 memory limits
  - Produce GeoTIFF, classified PNG, class-wise area CSV, and JSON report
"""

from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rasterio_mask
import requests
from shapely import force_2d
from shapely.geometry import mapping

from agent import gee_agent

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs" / "INDEX_CHANGE"
OUT_DIR.mkdir(parents=True, exist_ok=True)

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
NODATA_FLOAT = -9999.0

INDEX_SPECS = {
    "NDVI": {
        "bands": ["B8", "B4"],
        "sign": "post_minus_pre",
        "label": "ΔNDVI (post − pre)",
        "cmap": "RdYlGn",
        "vmin": -0.4, "vmax": 0.4,
        "classes": [
            ("Severe loss", -2.0, -0.3),
            ("Moderate loss", -0.3, -0.1),
            ("Stable", -0.1, 0.1),
            ("Moderate gain", 0.1, 0.3),
            ("Strong gain", 0.3, 2.01),
        ],
    },
    "NDBI": {
        "bands": ["B11", "B8"],
        "sign": "post_minus_pre",
        "label": "ΔNDBI (post − pre)",
        "cmap": "RdYlBu_r",
        "vmin": -0.35, "vmax": 0.35,
        "classes": [
            ("Strong urban decrease", -2.0, -0.3),
            ("Moderate urban decrease", -0.3, -0.1),
            ("Stable", -0.1, 0.1),
            ("Moderate urban growth", 0.1, 0.3),
            ("Strong urban growth", 0.3, 2.01),
        ],
    },
    "NBR": {
        "bands": ["B8", "B12"],
        "sign": "pre_minus_post",  # USGS standard dNBR = NBR_pre - NBR_post
        "label": "dNBR (pre − post)",
        "cmap": "RdYlGn_r",
        "vmin": -0.25, "vmax": 0.66,
        "classes": [
            ("Enhanced regrowth", -2.0, -0.1),
            ("Unburned / stable", -0.1, 0.1),
            ("Low burn severity", 0.1, 0.27),
            ("Moderate-low severity", 0.27, 0.44),
            ("Moderate-high severity", 0.44, 0.66),
            ("High burn severity", 0.66, 2.01),
        ],
    },
    "NDWI": {
        "bands": ["B3", "B8"],
        "sign": "post_minus_pre",
        "label": "ΔNDWI (post − pre)",
        "cmap": "RdBu",
        "vmin": -0.35, "vmax": 0.35,
        "classes": [
            ("Strong drying / water loss", -2.0, -0.25),
            ("Moderate drying", -0.25, -0.08),
            ("Stable", -0.08, 0.08),
            ("Moderate wetting", 0.08, 0.25),
            ("Water expansion / flood", 0.25, 2.01),
        ],
    },
}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def extract_index_change_request(prompt):
    """Return (index_name, year_start, year_end) if prompt requests bi-temporal index change."""
    text = str(prompt or "").lower()
    if re.search(r"\b(dnbr|burn\s+severity|burn\s+scar|wildfire|fire\s+change|nbr\s+change)\b", text):
        idx = "NBR"
    elif re.search(r"\b(ndbi\s+change|delta\s+ndbi|d_?ndbi|urban\s+index\s+change)\b", text):
        idx = "NDBI"
    elif re.search(r"\b(ndwi\s+change|delta\s+ndwi|water\s+change|flood\s+change)\b", text):
        idx = "NDWI"
    elif re.search(r"\b(ndvi\s+change|delta\s+ndvi|d_?ndvi|vegetation\s+change|index\s+change|before\s+and\s+after)\b", text):
        idx = "NDVI"
    else:
        return None
    years = [int(y) for y in re.findall(r"\b(201[5-9]|202[0-6])\b", text)]
    if len(years) >= 2:
        y1, y2 = min(years[0], years[1]), max(years[0], years[1])
        if y1 == y2:
            y1 = max(2017, y2 - 3)
    else:
        y1, y2 = 2020, 2025
    return idx, y1, y2


def _s2_index_year(ee, ee_geom, year, bands, max_cloud=35):
    col = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(ee_geom)
        .filterDate(f"{int(year)}-01-01", f"{int(year)}-12-31")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .select(bands)
    )
    cnt = int(col.size().getInfo())
    if cnt == 0:
        col = (
            ee.ImageCollection(S2_COLLECTION)
            .filterBounds(ee_geom)
            .filterDate(f"{int(year)}-01-01", f"{int(year)}-12-31")
            .select(bands)
        )
        cnt = int(col.size().getInfo())
    if cnt == 0:
        raise ValueError(f"No Sentinel-2 scenes available for year {year}.")
    return col.median().normalizedDifference(bands).clip(ee_geom), cnt


def run_index_change(
    aoi_gdf,
    aoi_name,
    index_type="NDVI",
    year_start=2020,
    year_end=2025,
    scale=None,
    project_id=None,
):
    """Compute lossless float32 bi-temporal spectral index change for an AOI."""
    idx = str(index_type).upper()
    if idx == "DNBR":
        idx = "NBR"
    if idx not in INDEX_SPECS:
        raise ValueError(f"Unsupported index change type: {idx}. Use one of {list(INDEX_SPECS.keys())}.")

    spec = INDEX_SPECS[idx]
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)

    im1, n1 = _s2_index_year(ee, ee_geom, year_start, spec["bands"])
    im2, n2 = _s2_index_year(ee, ee_geom, year_end, spec["bands"])

    diff_img = (im1.subtract(im2) if spec["sign"] == "pre_minus_post" else im2.subtract(im1)).rename("delta").toFloat()

    base_scale = gee_agent.choose_safe_scale(wgs84_gdf, native_scale=20, num_bands=1, requested_scale=scale)
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    tag = "DNBR" if idx == "NBR" else f"DELTA_{idx}"
    out_tif = OUT_DIR / f"{tag}_{safe}_{year_start}_{year_end}.tif"
    out_png = OUT_DIR / f"{tag}_{safe}_{year_start}_{year_end}.png"
    out_csv = OUT_DIR / f"{tag}_{safe}_{year_start}_{year_end}.csv"
    out_json = OUT_DIR / f"{tag}_{safe}_{year_start}_{year_end}_REPORT.json"
    tmp_tif = OUT_DIR / f"_tmp_{tag}_{safe}.tif"

    used_scale = base_scale
    last_err = None
    downloaded = False
    for attempt in (base_scale, base_scale * 2, base_scale * 4):
        url = diff_img.getDownloadURL({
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
        raise RuntimeError(f"GEE index change download failed: {last_err}")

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
                dst.set_band_description(1, tag)
            saved_tif = str(out_tif)
        except (PermissionError, OSError):
            alt_tif = out_tif.with_name(f"{out_tif.stem}_latest.tif")
            with rasterio.open(alt_tif, "w", **profile) as dst:
                dst.write(vals, 1)
                dst.set_band_description(1, tag)
            saved_tif = str(alt_tif)
    tmp_tif.unlink(missing_ok=True)

    valid = vals[(vals != NODATA_FLOAT) & np.isfinite(vals)]
    px_km2 = (used_scale * used_scale) / 1e6
    total_px = int(valid.size)
    total_km2 = round(total_px * px_km2, 3)

    cls_rows = []
    for cname, lo, hi in spec["classes"]:
        cnt = int(np.sum((valid >= lo) & (valid < hi)))
        pct = (cnt / total_px * 100.0) if total_px > 0 else 0.0
        cls_rows.append({
            "class_name": cname,
            "range": f"[{lo}, {hi})",
            "pixels": cnt,
            "area_km2": round(cnt * px_km2, 3),
            "percentage": round(pct, 2),
        })
    pd.DataFrame(cls_rows).to_csv(out_csv, index=False, encoding="utf-8")

    masked = np.ma.masked_where((vals == NODATA_FLOAT) | (~np.isfinite(vals)), vals)
    cmap = plt.get_cmap(spec["cmap"]).copy()
    cmap.set_bad(color="#0B1120")

    fig, ax = plt.subplots(figsize=(10.5, 8.8), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    im = ax.imshow(masked, cmap=cmap, vmin=spec["vmin"], vmax=spec["vmax"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label(spec["label"], color="#E2E8F0")
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")
    ax.set_title(
        f"{spec['label']} — {aoi_name} ({year_start} → {year_end})\n"
        f"Lossless float32 · Scale: {used_scale} m · Mean: {float(np.mean(valid)):+.4f}",
        color="#F8FAFC", fontsize=12, fontweight="bold", pad=12,
    )
    ax.axis("off")
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)

    rep = {
        "module": f"Bi-Temporal Spectral Index Change ({tag})",
        "collection": S2_COLLECTION,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "index_type": idx,
        "formula": spec["label"],
        "year_start": int(year_start),
        "year_end": int(year_end),
        "scenes_start": n1,
        "scenes_end": n2,
        "scale_meters": used_scale,
        "crs": target_crs,
        "dtype": "float32",
        "statistics": {
            "min": round(float(np.min(valid)), 4) if total_px else 0.0,
            "max": round(float(np.max(valid)), 4) if total_px else 0.0,
            "mean": round(float(np.mean(valid)), 4) if total_px else 0.0,
            "median": round(float(np.median(valid)), 4) if total_px else 0.0,
            "std": round(float(np.std(valid)), 4) if total_px else 0.0,
            "total_area_km2": total_km2,
        },
        "classes": cls_rows,
        "outputs": {
            "geotiff": saved_tif,
            "quicklook_png": str(out_png),
            "summary_csv": str(out_csv),
            "report_json": str(out_json),
        },
    }
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
