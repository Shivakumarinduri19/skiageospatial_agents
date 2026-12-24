"""
FastSAM-s (YOLOv8-seg) Geospatial Digitizer.

Auto-segments or prompt-segments objects (buildings, waterbodies, fields, roads)
from any georeferenced GeoTIFF using FastSAM-s on GPU (RTX CUDA) with automatic
CPU fallback, then polygonizes masks into georeferenced GeoJSON + GeoPackage + PNG.
"""

from pathlib import Path
from io import BytesIO
import json
import math
import os
import re
import tempfile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio
from rasterio.crs import CRS
from rasterio.features import shapes as rasterio_shapes
from rasterio.mask import mask as rasterio_mask
from rasterio.transform import Affine, from_bounds
import requests
from shapely import make_valid
from shapely.geometry import shape

try:
    import pyproj
    _proj_dir = pyproj.datadir.get_data_dir()
    if _proj_dir and os.path.isdir(_proj_dir):
        os.environ["PROJ_DATA"] = _proj_dir
        os.environ["PROJ_LIB"] = _proj_dir
except Exception:
    pass

_WEB_MERCATOR_PROJ4 = (
    "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 "
    "+x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DIGITIZE_DIR = OUTPUT_DIR / "DIGITIZED"
DIGITIZE_DIR.mkdir(parents=True, exist_ok=True)

_FASTSAM_MODEL = None


def _safe(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name or "SCENE")).strip("_").upper() or "SCENE"


def _get_fastsam_model(weights="FastSAM-s.pt"):
    """Lazy-load FastSAM-s model and pick CUDA if available."""
    global _FASTSAM_MODEL
    import torch
    from ultralytics import FastSAM

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if _FASTSAM_MODEL is None:
        weights_path = DIGITIZE_DIR / weights
        model_ref = str(weights_path) if weights_path.exists() else weights
        _FASTSAM_MODEL = FastSAM(model_ref)
    return _FASTSAM_MODEL, device


def _find_default_raster():
    """Pick the best available local or GEE GeoTIFF for digitization."""
    candidates = [
        OUTPUT_DIR / "PREPROCESSED" / "LISS3_FALSE_COLOUR.tif",
        OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif",
    ]
    for folder in (OUTPUT_DIR / "GEE", DATA_DIR):
        if folder.exists():
            candidates.extend(sorted(folder.glob("*.tif")) + sorted(folder.glob("*.tiff")))
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat_deg)))
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _tile_bounds_3857(xtile, ytile, zoom):
    """Return (minx, miny, maxx, maxy) in EPSG:3857 for an XYZ tile."""
    origin = 20037508.342789244
    n = 2.0 ** zoom
    tile_span = (2.0 * origin) / n
    minx = -origin + xtile * tile_span
    maxx = minx + tile_span
    maxy = origin - ytile * tile_span
    miny = maxy - tile_span
    return minx, miny, maxx, maxy


def fetch_basemap_geotiff(
    aoi_gdf=None,
    center_lat=None,
    center_lon=None,
    bbox_wgs84=None,
    zoom=17,
    max_tiles_per_side=4,
    basemap="esri_imagery",
    aoi_name="BASEMAP",
):
    """
    Download XYZ satellite basemap tiles (Esri World Imagery or OSM) and stitch
    them into a georeferenced EPSG:3857 GeoTIFF for FastSAM-s digitization.
    """
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass

    zoom = max(12, min(19, int(zoom)))
    if bbox_wgs84 is not None and len(bbox_wgs84) == 4:
        w, s, e, n_lat = map(float, bbox_wgs84)
        c_lat = (s + n_lat) / 2.0
        c_lon = (w + e) / 2.0
    elif center_lat is not None and center_lon is not None:
        c_lat, c_lon = float(center_lat), float(center_lon)
        w = s = e = n_lat = None
    elif aoi_gdf is not None and len(aoi_gdf) > 0:
        wgs = aoi_gdf.to_crs("EPSG:4326")
        w, s, e, n_lat = map(float, wgs.total_bounds)
        c_lat = (s + n_lat) / 2.0
        c_lon = (w + e) / 2.0
    else:
        # Default to Hyderabad center if no AOI/coords given
        c_lat, c_lon = 17.3850, 78.4867
        w = s = e = n_lat = None

    cx, cy = _deg2num(c_lat, c_lon, zoom)
    if w is not None:
        x0, y1 = _deg2num(s, w, zoom)
        x1, y0 = _deg2num(n_lat, e, zoom)
        x_min, x_max = min(x0, x1), max(x0, x1)
        y_min, y_max = min(y0, y1), max(y0, y1)
        # Clamp large AOIs (like whole districts) to a crisp central window
        if (x_max - x_min + 1) > max_tiles_per_side:
            half = max_tiles_per_side // 2
            x_min, x_max = cx - half, cx + (max_tiles_per_side - half - 1)
        if (y_max - y_min + 1) > max_tiles_per_side:
            half = max_tiles_per_side // 2
            y_min, y_max = cy - half, cy + (max_tiles_per_side - half - 1)
    else:
        half = max_tiles_per_side // 2
        x_min, x_max = cx - half, cx + (max_tiles_per_side - half - 1)
        y_min, y_max = cy - half, cy + (max_tiles_per_side - half - 1)

    url_tpl = (
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        if basemap == "osm"
        else "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    )
    headers = {"User-Agent": "GeoSpatialAIAgent/1.0 (local geospatial research tool)"}

    nx_tiles = x_max - x_min + 1
    ny_tiles = y_max - y_min + 1
    canvas = np.zeros((ny_tiles * 256, nx_tiles * 256, 3), dtype=np.uint8)

    for row_i, ty in enumerate(range(y_min, y_max + 1)):
        for col_i, tx in enumerate(range(x_min, x_max + 1)):
            url = url_tpl.format(z=zoom, x=tx, y=ty)
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            tile_img = Image.open(BytesIO(resp.content)).convert("RGB")
            r0, c0 = row_i * 256, col_i * 256
            canvas[r0 : r0 + 256, c0 : c0 + 256] = np.asarray(tile_img, dtype=np.uint8)

    tl_minx, _, _, tl_maxy = _tile_bounds_3857(x_min, y_min, zoom)
    _, br_miny, br_maxx, _ = _tile_bounds_3857(x_max, y_max, zoom)
    tf = from_bounds(tl_minx, br_miny, br_maxx, tl_maxy, canvas.shape[1], canvas.shape[0])

    out_tif = DIGITIZE_DIR / f"BASEMAP_{_safe(aoi_name)}_{basemap.upper()}_Z{zoom}.tif"
    arr_chw = np.transpose(canvas, (2, 0, 1))
    try:
        crs_3857 = CRS.from_epsg(3857)
    except Exception:
        crs_3857 = CRS.from_proj4(_WEB_MERCATOR_PROJ4)
    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=canvas.shape[0],
        width=canvas.shape[1],
        count=3,
        dtype="uint8",
        crs=crs_3857,
        transform=tf,
    ) as dst:
        dst.write(arr_chw)

    return out_tif


def _classify_mask(mask_u8, rgb, raw_arr=None):
    """Classify a digitized mask into Vegetation, Water, Built-up / Structure, or Open / Impervious."""
    m_bool = mask_u8 == 1
    if not np.any(m_bool):
        return "Open / Impervious"

    if raw_arr is not None and raw_arr.shape[0] >= 4:
        g = raw_arr[1][m_bool].astype(np.float32)
        r = raw_arr[2][m_bool].astype(np.float32)
        nir = raw_arr[3][m_bool].astype(np.float32)
        ndvi = float(np.nanmedian((nir - r) / (nir + r + 1e-6)))
        ndwi = float(np.nanmedian((g - nir) / (g + nir + 1e-6)))
        if ndwi > 0.08:
            return "Water"
        if ndvi > 0.25:
            return "Vegetation"

    px = rgb[m_bool].astype(np.float32)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    denom = r + g + b + 1e-6
    exg = float(np.mean((2.0 * g - r - b) / denom))
    blue_dom = float(np.mean((b - r) / denom))
    bright = float(np.mean(px) / 255.0)

    if blue_dom > 0.05 and bright < 0.48:
        return "Water"
    if exg > 0.07:
        return "Vegetation"
    if bright >= 0.42:
        return "Built-up / Structure"
    return "Open / Impervious"


_CLASS_COLORS = {
    "Vegetation": "#22C55E",
    "Water": "#0EA5E9",
    "Built-up / Structure": "#F59E0B",
    "Open / Impervious": "#A855F7",
}


def _to_uint8_rgb(arr):
    """Convert (C, H, W) raster array into (H, W, 3) uint8 RGB with 2-98% stretch."""
    c, h, w = arr.shape
    if c >= 4:
        bands = arr[[3, 2, 1]]  # NIR-R-G false color for 4+ band EO
    elif c == 3:
        bands = arr[:3]
    elif c == 2:
        bands = np.stack([arr[0], arr[1], arr[0]], axis=0)
    else:
        bands = np.repeat(arr[:1], 3, axis=0)

    out = np.zeros((h, w, 3), dtype=np.uint8)
    for idx in range(3):
        b = bands[idx].astype(np.float32)
        valid = np.isfinite(b) & (b != 0)
        if not np.any(valid):
            continue
        lo, hi = np.percentile(b[valid], [2.0, 98.0])
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((b - lo) / (hi - lo), 0.0, 1.0) * 255.0
        out[:, :, idx] = np.where(valid, scaled, 0).astype(np.uint8)
    return out


def run_fastsam_digitization(
    raster_path=None,
    aoi_gdf=None,
    aoi_name="SCENE",
    use_basemap=False,
    basemap="esri_imagery",
    zoom=17,
    center_lat=None,
    center_lon=None,
    bbox_wgs84=None,
    bboxes=None,
    points=None,
    labels=None,
    conf=0.35,
    iou=0.90,
    imgsz=1024,
    min_area_m2=25.0,
    simplify_tol_m=1.0,
    max_tile_px=1536,
):
    """
    Digitize all objects (or prompted boxes/points) in a GeoTIFF or satellite basemap
    using FastSAM-s.

    Returns dict with polygon count, total area, device used, and output paths.
    """
    from_basemap = bool(use_basemap or center_lat is not None or center_lon is not None or bbox_wgs84 is not None)
    if from_basemap:
        src_path = fetch_basemap_geotiff(
            aoi_gdf=aoi_gdf,
            center_lat=center_lat,
            center_lon=center_lon,
            bbox_wgs84=bbox_wgs84,
            zoom=zoom,
            basemap=basemap,
            aoi_name=aoi_name,
        )
    else:
        src_path = Path(raster_path) if raster_path else _find_default_raster()
        if src_path is None or not src_path.exists():
            src_path = fetch_basemap_geotiff(
                aoi_gdf=aoi_gdf, zoom=zoom, basemap=basemap, aoi_name=aoi_name
            )
            from_basemap = True

    with rasterio.open(src_path) as src:
        crs = src.crs
        if not from_basemap and aoi_gdf is not None and len(aoi_gdf) > 0 and crs is not None:
            aoi_proj = aoi_gdf.to_crs(crs)
            arr, transform = rasterio_mask(src, aoi_proj.geometry.tolist(), crop=True, filled=True)
        else:
            arr = src.read()
            transform = src.transform

    _, h, w = arr.shape
    # Center-crop oversized rasters to keep FastSAM-s tile inference crisp and fast
    if max(h, w) > max_tile_px:
        r0 = max(0, (h - max_tile_px) // 2)
        c0 = max(0, (w - max_tile_px) // 2)
        r1 = min(h, r0 + max_tile_px)
        c1 = min(w, c0 + max_tile_px)
        arr = arr[:, r0:r1, c0:c1]
        transform = transform * Affine.translation(c0, r0)
        _, h, w = arr.shape

    rgb = _to_uint8_rgb(arr)
    model, device = _get_fastsam_model()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = Path(tmp.name)
    plt.imsave(tmp_png, rgb)

    try:
        predict_kwargs = {
            "source": str(tmp_png),
            "device": device,
            "retina_masks": True,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "verbose": False,
        }
        if bboxes:
            predict_kwargs["bboxes"] = bboxes
        if points:
            predict_kwargs["points"] = points
            predict_kwargs["labels"] = labels or [1] * len(points)

        try:
            results = model(**predict_kwargs)
        except RuntimeError as err:
            if "cuda" in str(err).lower() or "out of memory" in str(err).lower():
                device = "cpu"
                predict_kwargs["device"] = "cpu"
                results = model(**predict_kwargs)
            else:
                raise
    finally:
        if tmp_png.exists():
            tmp_png.unlink(missing_ok=True)

    # Extract binary masks, auto-classify, and polygonize with rasterio transform
    records = []
    frame_area_px = float(h * w)
    if results and results[0].masks is not None:
        masks_np = results[0].masks.data.cpu().numpy()
        for m_idx, m in enumerate(masks_np):
            mask_u8 = (m > 0.5).astype(np.uint8)
            px_area = float(mask_u8.sum())
            if px_area < 9 or (px_area / frame_area_px) > 0.75:
                continue
            cls_label = _classify_mask(mask_u8, rgb, raw_arr=None if from_basemap else arr)
            for geom_dict, val in rasterio_shapes(mask_u8, mask=(mask_u8 == 1), transform=transform):
                if val != 1:
                    continue
                geom = make_valid(shape(geom_dict))
                if geom.is_empty:
                    continue
                records.append({
                    "feature_id": len(records) + 1,
                    "mask_idx": m_idx,
                    "class_label": cls_label,
                    "geometry": geom,
                })

    if records:
        gdf = gpd.GeoDataFrame(records, crs=crs)
        # Compute metric area and simplify in UTM/metric CRS
        metric_crs = gdf.estimate_utm_crs() if (crs and crs.is_geographic) else crs
        if metric_crs is not None:
            gdf_m = gdf.to_crs(metric_crs)
            gdf["area_m2"] = gdf_m.geometry.area.round(2)
            gdf = gdf[gdf["area_m2"] >= float(min_area_m2)].copy()
            if simplify_tol_m > 0 and len(gdf) > 0:
                gdf_m = gdf.to_crs(metric_crs)
                gdf["geometry"] = gdf_m.geometry.simplify(simplify_tol_m, preserve_topology=True).to_crs(crs)
        else:
            gdf["area_m2"] = gdf.geometry.area.round(2)
        gdf = gdf.sort_values("area_m2", ascending=False).reset_index(drop=True)
        gdf["feature_id"] = np.arange(1, len(gdf) + 1)
    else:
        gdf = gpd.GeoDataFrame(columns=["feature_id", "mask_idx", "class_label", "area_m2", "geometry"], crs=crs)

    tag = _safe(aoi_name)
    out_geojson = DIGITIZE_DIR / f"DIGITIZED_{tag}_FASTSAM.geojson"
    out_gpkg = DIGITIZE_DIR / f"DIGITIZED_{tag}_FASTSAM.gpkg"
    out_png = DIGITIZE_DIR / f"DIGITIZED_{tag}_FASTSAM.png"
    out_json = DIGITIZE_DIR / f"DIGITIZED_{tag}_FASTSAM_REPORT.json"

    if len(gdf) > 0:
        (gdf.to_crs("EPSG:4326") if crs else gdf).to_file(out_geojson, driver="GeoJSON")
        gdf.to_file(out_gpkg, driver="GPKG")
    else:
        out_geojson.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
        gdf.to_file(out_gpkg, driver="GPKG")

    # Quicklook side-by-side comparison PNG
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="white")
    axes[0].imshow(rgb)
    axes[0].set_title(f"Input Imagery ({src_path.name})", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(rgb)
    if len(gdf) > 0:
        # Plot in pixel coordinates colored by auto-classified land cover
        inv_tf = ~transform
        seen_classes = set()
        for _, row in gdf.iterrows():
            geom = row.geometry
            cls_l = row.get("class_label", "Open / Impervious")
            col_hex = _CLASS_COLORS.get(cls_l, "#22C55E")
            polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
            for poly in polys:
                xs, ys = poly.exterior.xy
                px_coords = [inv_tf * (x, y) for x, y in zip(xs, ys)]
                lbl = cls_l if cls_l not in seen_classes else None
                seen_classes.add(cls_l)
                axes[1].plot([p[0] for p in px_coords], [p[1] for p in px_coords], color=col_hex, linewidth=1.3, label=lbl)
        if seen_classes:
            axes[1].legend(loc="lower right", fontsize=7.5, framealpha=0.85)
    axes[1].set_title(f"FastSAM-s Digitized ({len(gdf)} polygons, {device})", fontweight="bold")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    class_breakdown = {}
    if len(gdf) > 0:
        for cls_l, grp in gdf.groupby("class_label"):
            class_breakdown[str(cls_l)] = {
                "count": int(len(grp)),
                "area_km2": round(float(grp["area_m2"].sum()) / 1e6, 4),
            }

    total_area_km2 = round(float(gdf["area_m2"].sum()) / 1e6, 4) if len(gdf) > 0 else 0.0
    report = {
        "module": "FastSAM-s Geospatial Digitizer",
        "model": "FastSAM-s.pt",
        "device": device,
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "source_raster": str(src_path),
        "tile_pixels": [int(h), int(w)],
        "polygon_count": int(len(gdf)),
        "total_area_km2": total_area_km2,
        "class_breakdown": class_breakdown,
        "outputs": {
            "geojson": str(out_geojson),
            "gpkg": str(out_gpkg),
            "quicklook_png": str(out_png),
            "report_json": str(out_json),
        },
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
