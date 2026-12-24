"""
All-in-One Vector Spatial Analysis Module.

Supports: buffer, clip, intersection, union, difference (erase),
symmetric_difference, dissolve, spatial_join, nearest, and centroid.
Automatically projects to metric UTM CRS for accurate distance/area operations
and exports GeoJSON + GeoPackage + PNG quicklook + JSON report.
"""

from pathlib import Path
from io import BytesIO
import json
import math
import re

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
SPATIAL_DIR = OUTPUT_DIR / "SPATIAL_ANALYSIS"
SPATIAL_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_OPS = (
    "buffer",
    "clip",
    "intersection",
    "union",
    "difference",
    "symmetric_difference",
    "dissolve",
    "spatial_join",
    "nearest",
    "centroid",
)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name or "LAYER")).strip("_").upper() or "LAYER"


def _load_layer(source):
    """Load a GeoDataFrame from a GeoDataFrame, file path, or Indian AOI name."""
    if isinstance(source, gpd.GeoDataFrame):
        gdf = source.copy()
        label = "GDF"
    else:
        p = Path(str(source))
        if p.exists() and p.is_file():
            gdf = gpd.read_file(p)
            label = p.stem
        else:
            from agent import vector_agent
            gdf, match = vector_agent.load_admin_polygon(str(source))
            label = match.get("name", str(source))

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf, label


def _fetch_esri_basemap_extent(bounds_3857, zoom_cap=16):
    """Fetch Esri World Imagery XYZ tiles covering an EPSG:3857 extent for map backgrounds."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass

    minx, miny, maxx, maxy = map(float, bounds_3857)
    origin = 20037508.342789244
    span = max(maxx - minx, maxy - miny, 500.0)
    pad = span * 0.12
    minx, miny, maxx, maxy = minx - pad, miny - pad, maxx + pad, maxy + pad

    # Pick zoom so grid is ~3-5 tiles across
    zoom = 12
    for z in range(18, 5, -1):
        tile_m = (2.0 * origin) / (2.0 ** z)
        if (maxx - minx) / tile_m <= 5.0 and (maxy - miny) / tile_m <= 5.0:
            zoom = min(z, zoom_cap)
            break

    n = 2.0 ** zoom
    tile_m = (2.0 * origin) / n
    tx0 = max(0, int((minx + origin) / tile_m))
    tx1 = min(int(n) - 1, int((maxx + origin) / tile_m))
    ty0 = max(0, int((origin - maxy) / tile_m))
    ty1 = min(int(n) - 1, int((origin - miny) / tile_m))

    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    if nx <= 0 or ny <= 0 or nx * ny > 36:
        return None, None

    canvas = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    headers = {"User-Agent": "GeoSpatialAIAgent/1.0"}
    url_tpl = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

    for r_i, ty in enumerate(range(ty0, ty1 + 1)):
        for c_i, tx in enumerate(range(tx0, tx1 + 1)):
            resp = requests.get(url_tpl.format(z=zoom, x=tx, y=ty), headers=headers, timeout=12)
            resp.raise_for_status()
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            canvas[r_i * 256 : (r_i + 1) * 256, c_i * 256 : (c_i + 1) * 256] = np.asarray(img, dtype=np.uint8)

    ext_left = -origin + tx0 * tile_m
    ext_right = -origin + (tx1 + 1) * tile_m
    ext_top = origin - ty0 * tile_m
    ext_bot = origin - (ty1 + 1) * tile_m
    return canvas, [ext_left, ext_right, ext_bot, ext_top]


def run_spatial_analysis(
    operation,
    layer_a,
    layer_b=None,
    distance_m=500.0,
    dissolve_by=None,
    dissolve_all=False,
    predicate="intersects",
    tag=None,
):
    """
    Execute a vector spatial analysis operation (`operation` in SUPPORTED_OPS).

    Returns a structured report dict with feature counts, area (km2), and output paths.
    """
    op = str(operation or "").strip().lower().replace(" ", "_")
    if op == "erase":
        op = "difference"
    if op not in SUPPORTED_OPS:
        raise ValueError(f"Unsupported operation '{operation}'. Choose from: {', '.join(SUPPORTED_OPS)}")

    gdf_a, lbl_a = _load_layer(layer_a)
    wgs_a = gdf_a.to_crs("EPSG:4326")
    try:
        metric_crs = wgs_a.estimate_utm_crs()
    except Exception:
        metric_crs = "EPSG:3857"

    proj_a = wgs_a.to_crs(metric_crs)
    proj_b = None
    lbl_b = None
    if layer_b is not None:
        gdf_b, lbl_b = _load_layer(layer_b)
        proj_b = gdf_b.to_crs(metric_crs)

    if op == "buffer":
        buf_geoms = proj_a.geometry.buffer(float(distance_m))
        out_proj = proj_a.copy()
        out_proj["geometry"] = buf_geoms
        out_proj["buffer_m"] = float(distance_m)
        if dissolve_all and len(out_proj) > 0:
            out_proj = gpd.GeoDataFrame(
                [{"buffer_m": float(distance_m), "geometry": out_proj.geometry.union_all()}],
                crs=metric_crs,
            )
    elif op == "clip":
        if proj_b is None:
            raise ValueError("`clip` requires `layer_b` (clip boundary).")
        out_proj = gpd.clip(proj_a, proj_b)
    elif op in ("intersection", "union", "difference", "symmetric_difference"):
        if proj_b is None:
            raise ValueError(f"`{op}` requires `layer_b`.")
        out_proj = gpd.overlay(proj_a, proj_b, how=op, keep_geom_type=False)
    elif op == "dissolve":
        if dissolve_by and dissolve_by in proj_a.columns:
            out_proj = proj_a.dissolve(by=dissolve_by, as_index=False)
        else:
            out_proj = gpd.GeoDataFrame(
                [{"feature_count": int(len(proj_a)), "geometry": proj_a.geometry.union_all()}],
                crs=metric_crs,
            )
    elif op == "spatial_join":
        if proj_b is None:
            raise ValueError("`spatial_join` requires `layer_b`.")
        out_proj = gpd.sjoin(proj_a, proj_b, how="inner", predicate=predicate)
    elif op == "nearest":
        if proj_b is None:
            raise ValueError("`nearest` requires `layer_b`.")
        out_proj = gpd.sjoin_nearest(proj_a, proj_b, how="left", distance_col="nearest_dist_m")
    else:  # centroid
        out_proj = proj_a.copy()
        out_proj["geometry"] = proj_a.geometry.centroid

    out_proj = out_proj[~out_proj.geometry.is_empty & out_proj.geometry.notna()].copy()
    if len(out_proj) > 0:
        out_proj["area_km2"] = (out_proj.geometry.area / 1e6).round(4)
    else:
        out_proj["area_km2"] = []

    run_tag = _safe(tag or (f"{op}_{lbl_a}_{lbl_b}" if lbl_b else f"{op}_{lbl_a}"))
    out_geojson = SPATIAL_DIR / f"SPATIAL_{run_tag}.geojson"
    out_gpkg = SPATIAL_DIR / f"SPATIAL_{run_tag}.gpkg"
    out_png = SPATIAL_DIR / f"SPATIAL_{run_tag}.png"
    out_json = SPATIAL_DIR / f"SPATIAL_{run_tag}_REPORT.json"

    out_wgs = out_proj.to_crs("EPSG:4326")
    if len(out_wgs) > 0:
        out_wgs.to_file(out_geojson, driver="GeoJSON")
        out_proj.to_file(out_gpkg, driver="GPKG")
    else:
        out_geojson.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        out_proj.to_file(out_gpkg, driver="GPKG")

    # Quicklook overlay PNG over Esri World Imagery basemap (EPSG:3857)
    fig, ax = plt.subplots(figsize=(8.8, 7.4), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    a_3857 = proj_a.to_crs("EPSG:3857")
    b_3857 = proj_b.to_crs("EPSG:3857") if proj_b is not None else None
    out_3857 = out_proj.to_crs("EPSG:3857")

    ref_bounds = out_3857.total_bounds if len(out_3857) > 0 else a_3857.total_bounds
    try:
        bm_img, bm_ext = _fetch_esri_basemap_extent(ref_bounds)
        if bm_img is not None:
            ax.imshow(bm_img, extent=bm_ext, zorder=0)
            ax.set_xlim(bm_ext[0], bm_ext[1])
            ax.set_ylim(bm_ext[2], bm_ext[3])
    except Exception:
        pass

    if len(a_3857) > 0:
        a_3857.plot(ax=ax, color="#CBD5E1", edgecolor="#F8FAFC", linewidth=0.7, alpha=0.35, zorder=1)
    if b_3857 is not None and len(b_3857) > 0:
        b_3857.plot(ax=ax, color="none", edgecolor="#38BDF8", linewidth=1.4, linestyle="--", zorder=2)
    if len(out_3857) > 0:
        out_3857.plot(ax=ax, color="#10B981", edgecolor="#ECFDF5", linewidth=1.2, alpha=0.65, zorder=3)
    ax.set_title(f"Spatial Analysis: {op.upper()} ({len(out_proj)} feature(s)) · Esri World Imagery", color="#F8FAFC", fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, facecolor="#0B1120")
    plt.close(fig)

    total_area_km2 = round(float(out_proj["area_km2"].sum()), 4) if len(out_proj) > 0 else 0.0
    report = {
        "module": "All-in-One Spatial Analysis",
        "operation": op,
        "status": "SUCCESS",
        "input_a_features": int(len(proj_a)),
        "input_b_features": int(len(proj_b)) if proj_b is not None else 0,
        "output_features": int(len(out_proj)),
        "total_area_km2": total_area_km2,
        "metric_crs": str(metric_crs),
        "outputs": {
            "geojson": str(out_geojson),
            "gpkg": str(out_gpkg),
            "quicklook_png": str(out_png),
            "report_json": str(out_json),
        },
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
