from pathlib import Path
from datetime import date, timedelta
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
# PROJECT PATHS & DYNAMIC WORLD CONSTANTS
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent
OUTPUT_DIR = BASE_DIR / "outputs"
LULC_DIR = OUTPUT_DIR / "LULC"

LULC_DIR.mkdir(parents=True, exist_ok=True)

DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
NODATA_UINT8 = 255

# Official Dynamic World V1 class definitions & palette
DW_CLASSES = {
    0: {"name": "Water", "color": "#419BDF"},
    1: {"name": "Trees", "color": "#397D49"},
    2: {"name": "Grass", "color": "#88B053"},
    3: {"name": "Flooded Vegetation", "color": "#7A87C6"},
    4: {"name": "Crops", "color": "#E49635"},
    5: {"name": "Shrub & Scrub", "color": "#DFC35A"},
    6: {"name": "Built Area", "color": "#C4281B"},
    7: {"name": "Bare Ground", "color": "#A59B8F"},
    8: {"name": "Snow & Ice", "color": "#B39FE1"},
}


# ==========================================
# HELPERS
# ==========================================

def _safe_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def _build_dw_composite(ee, ee_geom, start_date=None, end_date=None):
    if not end_date:
        end_date = date.today().isoformat()
    if not start_date:
        start_date = (date.today() - timedelta(days=90)).isoformat()

    col = (
        ee.ImageCollection(DW_COLLECTION)
        .filterBounds(ee_geom)
        .filterDate(start_date, end_date)
    )
    scene_count = int(col.size().getInfo())
    if scene_count == 0:
        raise ValueError(
            f"No Dynamic World V1 scenes found between {start_date} and {end_date}. "
            "Try expanding the date range."
        )

    # Mode label over the date window suppresses transient cloud/noise artifacts
    mode_img = col.select("label").reduce(ee.Reducer.mode()).rename("label").clip(ee_geom).toUint8()
    return mode_img, scene_count, start_date, end_date


def _compute_gee_area_stats(ee, mode_img, ee_geom, stat_scale=30):
    """Compute exact class-wise area (km2, ha, %) directly on GEE."""
    area_img = ee.Image.pixelArea().divide(1e6).addBands(mode_img)
    grouped = area_img.reduceRegion(
        reducer=ee.Reducer.sum().group(groupField=1, groupName="class_id"),
        geometry=ee_geom,
        scale=stat_scale,
        maxPixels=1e13,
        bestEffort=True,
    ).getInfo()

    groups = grouped.get("groups", []) if isinstance(grouped, dict) else []
    area_by_id = {}
    for g in groups:
        cid = int(g.get("class_id", -1))
        if cid in DW_CLASSES:
            area_by_id[cid] = float(g.get("sum", 0.0))

    total_km2 = sum(area_by_id.values())
    rows = []
    for cid, meta in DW_CLASSES.items():
        km2 = area_by_id.get(cid, 0.0)
        pct = (km2 / total_km2 * 100.0) if total_km2 > 0 else 0.0
        rows.append({
            "class_id": cid,
            "class_name": meta["name"],
            "color": meta["color"],
            "area_km2": round(km2, 4),
            "area_ha": round(km2 * 100.0, 2),
            "percentage": round(pct, 2),
        })

    rows.sort(key=lambda r: r["area_km2"], reverse=True)
    return rows, round(total_km2, 4)


def _render_lulc_map(lulc_tif, out_png, aoi_name, stats_rows, total_km2, start_date, end_date):
    with rasterio.open(lulc_tif) as src:
        arr = src.read(1)

    masked = np.ma.masked_where((arr == NODATA_UINT8) | (arr > 8), arr)

    colors = [DW_CLASSES[i]["color"] for i in range(9)]
    cmap = mcolors.ListedColormap(colors)
    cmap.set_bad(color="#111827")
    bounds = np.arange(-0.5, 9.5, 1.0)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    dominant = stats_rows[0] if stats_rows else None
    subtitle = (
        f"Dominant: {dominant['class_name']} ({dominant['percentage']:.1f}%)  |  "
        f"Total Area: {total_km2:,.1f} km²  |  {start_date} to {end_date}"
        if dominant else f"{start_date} to {end_date}"
    )

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(
        f"Dynamic World LULC — {aoi_name}\n{subtitle}",
        fontsize=12.5,
        pad=12,
        fontweight="bold",
    )
    ax.axis("off")

    # Legend showing present classes with %
    legend_handles = []
    for r in stats_rows:
        if r["percentage"] > 0.0:
            lbl = f"{r['class_name']} ({r['percentage']:.1f}% · {r['area_km2']:,.1f} km²)"
            legend_handles.append(
                mpatches.Patch(color=r["color"], label=lbl)
            )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            fontsize=9,
            title="Land Cover Classes",
            title_fontsize=10,
        )

    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ==========================================
# PUBLIC API
# ==========================================

def run_lulc_analysis(
    aoi_gdf,
    aoi_name,
    start_date=None,
    end_date=None,
    map_scale=None,
    stat_scale=30,
    project_id=None,
):
    """
    Fetch Dynamic World V1 mode LULC from Google Earth Engine for `aoi_gdf`,
    compute exact class-wise area statistics on GEE, download clipped uint8 GeoTIFF,
    and generate map PNG, stats CSV, and JSON report.
    """
    print("\n================================")
    print(" DYNAMIC WORLD LULC AGENT")
    print("================================")

    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe_name(aoi_name)

    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)
    mode_img, scene_count, start_date, end_date = _build_dw_composite(
        ee, ee_geom, start_date=start_date, end_date=end_date
    )
    print(f"AOI: {aoi_name} | Scenes: {scene_count} | Window: {start_date} -> {end_date}")

    # 1. Exact area stats on GEE
    print(f"Computing exact LULC area statistics at {stat_scale}m...")
    stats_rows, total_km2 = _compute_gee_area_stats(ee, mode_img, ee_geom, stat_scale=stat_scale)

    # 2. Download clipped categorical GeoTIFF
    chosen_scale = gee_agent.choose_safe_scale(
        wgs84_gdf, native_scale=10, num_bands=1, requested_scale=map_scale
    )
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    # Shift classes by +1 before GEE GeoTIFF export so Water (class 0) is NOT
    # confused with GEE's default nodata value (0) during download/masking.
    dl_img = mode_img.add(1).unmask(0).toUint8()

    url = dl_img.getDownloadURL({
        "region": ee_geom.bounds(),
        "scale": chosen_scale,
        "crs": target_crs,
        "format": "GEO_TIFF",
    })

    tmp_tif = LULC_DIR / f"_tmp_LULC_{safe}.tif"
    out_tif = LULC_DIR / f"LULC_{safe}_DW_{chosen_scale}m.tif"

    resp = requests.get(url, stream=True, timeout=300)
    resp.raise_for_status()
    with open(tmp_tif, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    # Clip strictly to the exact polygon boundary with nodata=255, shifting 1..9 -> 0..8
    aoi_proj = aoi_gdf.to_crs(target_crs).copy()
    aoi_proj["geometry"] = aoi_proj.geometry.apply(force_2d)
    poly_shapes = [
        mapping(g) for g in aoi_proj.geometry
        if g is not None and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")
    ]

    with rasterio.open(tmp_tif) as src:
        out_arr, out_transform = rasterio_mask(
            src, poly_shapes, crop=True, filled=True, nodata=0
        )
        shifted = out_arr[0]
        final_arr = np.where((shifted >= 1) & (shifted <= 9), shifted - 1, NODATA_UINT8).astype(np.uint8)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            height=final_arr.shape[0],
            width=final_arr.shape[1],
            transform=out_transform,
            dtype="uint8",
            nodata=NODATA_UINT8,
            compress="deflate",
        )
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(final_arr, 1)
            dst.set_band_description(1, "DW_LABEL")

    tmp_tif.unlink(missing_ok=True)

    # 3. Render color-coded LULC map PNG
    out_png = LULC_DIR / f"LULC_{safe}_DW.png"
    _render_lulc_map(out_tif, out_png, aoi_name, stats_rows, total_km2, start_date, end_date)

    # 4. Save CSV & JSON reports
    csv_path = LULC_DIR / f"LULC_{safe}_DW_STATS.csv"
    pd.DataFrame(stats_rows).to_csv(csv_path, index=False, encoding="utf-8")

    dominant = stats_rows[0] if stats_rows else None
    report = {
        "module": "Dynamic World LULC Analysis",
        "collection": DW_COLLECTION,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "date_range": {"start": start_date, "end": end_date},
        "scenes_used": scene_count,
        "stat_scale_meters": stat_scale,
        "map_scale_meters": chosen_scale,
        "crs": target_crs,
        "total_area_km2": total_km2,
        "total_area_ha": round(total_km2 * 100.0, 2),
        "dominant_class": dominant["class_name"] if dominant else None,
        "dominant_percentage": dominant["percentage"] if dominant else None,
        "classes": stats_rows,
        "outputs": {
            "geotiff": str(out_tif),
            "quicklook_png": str(out_png),
            "stats_csv": str(csv_path),
        },
        "note": (
            "Dynamic World V1 (10m) near-real-time land cover mode composite. "
            "Area statistics computed directly in Earth Engine at stat_scale_meters."
        ),
    }

    report_path = LULC_DIR / f"LULC_{safe}_DW_REPORT.json"
    latest_path = LULC_DIR / "LULC_LATEST_REPORT.json"
    for p in (report_path, latest_path):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)

    print(f"LULC complete! Dominant: {report['dominant_class']} ({report['dominant_percentage']}%)")
    print("GeoTIFF:", out_tif)
    print("Map PNG:", out_png)
    print("Stats CSV:", csv_path)
    return report


def export_lulc_to_drive(
    aoi_gdf,
    aoi_name,
    start_date=None,
    end_date=None,
    scale=10,
    drive_folder="GEOSPATIAL_AI_AGENT",
    project_id=None,
):
    """Queue a full-resolution 10m Dynamic World GeoTIFF export to Google Drive."""
    ee = gee_agent.init_gee(project_id=project_id)
    safe = _safe_name(aoi_name)
    ee_geom, wgs84_gdf = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)
    mode_img, scene_count, start_date, end_date = _build_dw_composite(
        ee, ee_geom, start_date=start_date, end_date=end_date
    )
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    desc = f"LULC_{safe}_DW_{scale}m"
    task = ee.batch.Export.image.toDrive(
        image=mode_img,
        description=desc,
        folder=drive_folder,
        fileNamePrefix=desc,
        region=ee_geom,
        scale=int(scale),
        crs=target_crs,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    task.start()
    return {
        "status": "EXPORT_STARTED",
        "task_id": task.id,
        "description": desc,
        "drive_folder": drive_folder,
        "scale_meters": int(scale),
        "scenes_used": scene_count,
        "date_range": {"start": start_date, "end": end_date},
    }


def extract_lulc_request(prompt):
    """Return True if prompt asks for LULC / Land Cover / Dynamic World stats."""
    text = str(prompt or "").lower()
    has_term = bool(
        re.search(
            r"\b(lulc|land\s*use|land\s*cover|landuse|landcover|dynamic\s*world|dynamoc\s*world|dynamicworld)\b",
            text,
        )
    )
    if not has_term:
        return False
    if re.search(r"^\s*(what is|explain|define)\b", text):
        if not re.search(r"\b(do|run|show|get|clip|stats?|area|map|analy[sz]e|for|of|od)\b", text):
            return False
    return True


def main():
    from agent import vector_agent
    gdf, match = vector_agent.load_admin_polygon("ADILABAD", level="district")
    run_lulc_analysis(gdf, match["name"])


if __name__ == "__main__":
    main()
