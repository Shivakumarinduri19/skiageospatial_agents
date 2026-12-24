from pathlib import Path
import csv
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.mask import mask as rasterio_mask
from rasterio.windows import Window
from shapely import force_2d
from shapely.geometry import box, mapping


# ==========================================
# PROJECT PATHS
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
NDVI_DIR = OUTPUT_DIR / "NDVI"
CONFIG_FILE = AGENT_DIR / "band_config.json"

NDVI_DIR.mkdir(parents=True, exist_ok=True)

NODATA_VALUE = -9999.0

NDVI_CLASSES = [
    ("Water / Non-Vegetation", -1.0, 0.0, "< 0.0"),
    ("Bare Soil / Built-up", 0.0, 0.2, "0.0 to 0.2"),
    ("Sparse Vegetation", 0.2, 0.4, "0.2 to 0.4"),
    ("Moderate Vegetation", 0.4, 0.6, "0.4 to 0.6"),
    ("Dense Vegetation", 0.6, 1.0001, ">= 0.6"),
]


# ==========================================
# HELPERS
# ==========================================

def _load_json(path):
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _norm_text(text):
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _match_band_role(text):
    norm = _norm_text(text)
    is_red = any(k in norm for k in ("red", "band3", "b3"))
    is_nir = any(k in norm for k in ("nir", "nearinfrared", "band4", "b4"))
    if is_red and not is_nir:
        return "RED"
    if is_nir and not is_red:
        return "NIR"
    return None


def detect_multiband_red_nir(file_path):
    """Detect (red_band, nir_band) 1-based indices inside a multiband GeoTIFF."""
    with rasterio.open(file_path) as src:
        if src.count < 2:
            return None, None
        red_idx = None
        nir_idx = None
        for idx in range(1, src.count + 1):
            desc = src.descriptions[idx - 1]
            tags = src.tags(idx)
            role = _match_band_role(f"{desc or ''} {tags}")
            if role == "RED" and red_idx is None:
                red_idx = idx
            elif role == "NIR" and nir_idx is None:
                nir_idx = idx
        if red_idx is None and nir_idx is None:
            # Sensible default for standard 4-band LISS-3 stack (GREEN, RED, NIR, SWIR)
            if src.count == 4:
                return 2, 3
        return red_idx, nir_idx


def resolve_ndvi_inputs(
    red_file=None,
    nir_file=None,
    stack_file=None,
    red_band=None,
    nir_band=None,
):
    """
    Resolve RED and NIR raster inputs.

    Returns a dict:
        {
            "mode": "separate" | "multiband",
            "red_path": Path,
            "nir_path": Path,
            "red_band": int,
            "nir_band": int,
            "source_label": str
        }
    """
    # 1. Explicit multiband file
    if stack_file is not None:
        stack_path = Path(stack_file)
        if not stack_path.exists():
            raise FileNotFoundError(f"Multiband file not found: {stack_path}")
        if red_band is None or nir_band is None:
            det_red, det_nir = detect_multiband_red_nir(stack_path)
            red_band = red_band or det_red
            nir_band = nir_band or det_nir
        if not red_band or not nir_band or red_band == nir_band:
            raise ValueError(
                f"Could not determine distinct RED and NIR bands in {stack_path.name}."
            )
        return {
            "mode": "multiband",
            "red_path": stack_path,
            "nir_path": stack_path,
            "red_band": int(red_band),
            "nir_band": int(nir_band),
            "source_label": f"{stack_path.name} (RED=B{red_band}, NIR=B{nir_band})",
        }

    # 2. Explicit separate files
    if red_file is not None and nir_file is not None:
        red_path = Path(red_file)
        nir_path = Path(nir_file)
        if not red_path.exists():
            raise FileNotFoundError(f"RED band file not found: {red_path}")
        if not nir_path.exists():
            raise FileNotFoundError(f"NIR band file not found: {nir_path}")
        return {
            "mode": "separate",
            "red_path": red_path,
            "nir_path": nir_path,
            "red_band": int(red_band or 1),
            "nir_band": int(nir_band or 1),
            "source_label": f"RED={red_path.name}, NIR={nir_path.name}",
        }

    # 3. Auto-detect from band_config.json
    config = _load_json(CONFIG_FILE)
    if config and "RED" in config and "NIR" in config:
        red_path = DATA_DIR / config["RED"]
        nir_path = DATA_DIR / config["NIR"]
        if red_path.exists() and nir_path.exists():
            return {
                "mode": "separate",
                "red_path": red_path,
                "nir_path": nir_path,
                "red_band": 1,
                "nir_band": 1,
                "source_label": f"band_config.json (RED={red_path.name}, NIR={nir_path.name})",
            }

    # 4. Auto-detect from LISS3_BAND_INVENTORY.json
    inventory = _load_json(OUTPUT_DIR / "LISS3_BAND_INVENTORY.json")
    if inventory and inventory.get("identified_bands"):
        red_entry = None
        nir_entry = None
        for entry in inventory["identified_bands"]:
            identity = entry.get("spectral_identity")
            if identity == "RED" and red_entry is None:
                red_entry = entry
            elif identity == "NIR" and nir_entry is None:
                nir_entry = entry
        if red_entry and nir_entry:
            red_path = DATA_DIR / red_entry["filename"]
            nir_path = DATA_DIR / nir_entry["filename"]
            if red_path.exists() and nir_path.exists():
                mode = "multiband" if red_path == nir_path else "separate"
                rb = int(red_entry.get("raster_band_number", 1))
                nb = int(nir_entry.get("raster_band_number", 1))
                return {
                    "mode": mode,
                    "red_path": red_path,
                    "nir_path": nir_path,
                    "red_band": rb,
                    "nir_band": nb,
                    "source_label": (
                        f"band_inventory (RED={red_path.name}:B{rb}, "
                        f"NIR={nir_path.name}:B{nb})"
                    ),
                }

    # 5. Auto-detect from preprocessed stack
    stack_path = OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif"
    if stack_path.exists():
        rb, nb = detect_multiband_red_nir(stack_path)
        if rb and nb:
            return {
                "mode": "multiband",
                "red_path": stack_path,
                "nir_path": stack_path,
                "red_band": rb,
                "nir_band": nb,
                "source_label": f"{stack_path.name} (RED=B{rb}, NIR=B{nb})",
            }

    # 6. Auto-detect from GeoTIFFs in data/
    raster_files = sorted(
        list(DATA_DIR.glob("*.tif")) + list(DATA_DIR.glob("*.tiff"))
    )
    red_match = None
    nir_match = None
    for path in raster_files:
        with rasterio.open(path) as src:
            if src.count >= 2:
                rb, nb = detect_multiband_red_nir(path)
                if rb and nb:
                    return {
                        "mode": "multiband",
                        "red_path": path,
                        "nir_path": path,
                        "red_band": rb,
                        "nir_band": nb,
                        "source_label": f"{path.name} (RED=B{rb}, NIR=B{nb})",
                    }
            else:
                role = _match_band_role(f"{path.stem} {src.descriptions[0] or ''}")
                if role == "RED" and red_match is None:
                    red_match = path
                elif role == "NIR" and nir_match is None:
                    nir_match = path

    if red_match and nir_match:
        return {
            "mode": "separate",
            "red_path": red_match,
            "nir_path": nir_match,
            "red_band": 1,
            "nir_band": 1,
            "source_label": f"auto-detected (RED={red_match.name}, NIR={nir_match.name})",
        }

    raise ValueError(
        "Could not automatically determine RED and NIR GeoTIFF inputs. "
        "Upload RED and NIR bands (or a multiband GeoTIFF) and configure them "
        "on the NDVI Analysis page or in agent/band_config.json."
    )


# ==========================================
# COMPUTE NDVI
# ==========================================

def compute_ndvi(inputs):
    red_src = rasterio.open(inputs["red_path"])
    nir_src = (
        red_src
        if inputs["red_path"] == inputs["nir_path"]
        else rasterio.open(inputs["nir_path"])
    )

    try:
        if red_src.crs is None or nir_src.crs is None:
            raise ValueError("Missing CRS in RED or NIR raster.")

        if red_src != nir_src:
            aligned = (
                red_src.width == nir_src.width
                and red_src.height == nir_src.height
                and red_src.crs == nir_src.crs
                and red_src.transform == nir_src.transform
            )
            if not aligned:
                raise ValueError(
                    "RED and NIR rasters are not spatially aligned. "
                    "Ensure they share identical dimensions, CRS, and transform."
                )

        if not (1 <= inputs["red_band"] <= red_src.count):
            raise ValueError(
                f"RED band index {inputs['red_band']} out of range for "
                f"{inputs['red_path'].name} ({red_src.count} bands)."
            )
        if not (1 <= inputs["nir_band"] <= nir_src.count):
            raise ValueError(
                f"NIR band index {inputs['nir_band']} out of range for "
                f"{inputs['nir_path'].name} ({nir_src.count} bands)."
            )

        width = red_src.width
        height = red_src.height
        transform = red_src.transform
        crs = red_src.crs

        res_x = abs(transform.a)
        res_y = abs(transform.e)
        is_projected = bool(crs.is_projected)
        pixel_area_km2 = (res_x * res_y) / 1_000_000.0 if is_projected else None

        profile = red_src.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="float32",
            nodata=NODATA_VALUE,
            compress="deflate",
            predictor=3,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )

        ndvi_tif = NDVI_DIR / "LISS3_NDVI.tif"

        # Streaming statistics
        total_pixels = width * height
        valid_count = 0
        sum_val = 0.0
        sum_sq = 0.0
        global_min = None
        global_max = None

        hist_bins = 2000
        hist = np.zeros(hist_bins, dtype=np.int64)
        class_counts = {name: 0 for name, _, _, _ in NDVI_CLASSES}

        tile_size = 512

        with rasterio.open(ndvi_tif, "w", **profile) as dst:
            dst.set_band_description(1, "NDVI")

            for row_off in range(0, height, tile_size):
                win_h = min(tile_size, height - row_off)
                for col_off in range(0, width, tile_size):
                    win_w = min(tile_size, width - col_off)
                    window = Window(col_off, row_off, win_w, win_h)

                    red_ma = red_src.read(
                        inputs["red_band"], window=window, masked=True
                    )
                    nir_ma = nir_src.read(
                        inputs["nir_band"], window=window, masked=True
                    )

                    red = np.asarray(red_ma.filled(np.nan), dtype=np.float32)
                    nir = np.asarray(nir_ma.filled(np.nan), dtype=np.float32)

                    denom = nir + red
                    valid_mask = (
                        np.isfinite(red)
                        & np.isfinite(nir)
                        & ~((red == 0) & (nir == 0))
                        & (denom != 0)
                    )

                    out = np.full((win_h, win_w), NODATA_VALUE, dtype=np.float32)

                    if np.any(valid_mask):
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ndvi = (
                                (nir[valid_mask] - red[valid_mask])
                                / denom[valid_mask]
                            )
                        finite_ndvi = np.isfinite(ndvi)
                        if np.any(finite_ndvi):
                            ndvi = np.clip(ndvi[finite_ndvi], -1.0, 1.0)
                            # Write back valid pixels only
                            target_mask = valid_mask.copy()
                            if not np.all(finite_ndvi):
                                target_mask[valid_mask] = finite_ndvi
                            out[target_mask] = ndvi

                            n = int(ndvi.size)
                            valid_count += n
                            b_min = float(ndvi.min())
                            b_max = float(ndvi.max())
                            global_min = (
                                b_min if global_min is None else min(global_min, b_min)
                            )
                            global_max = (
                                b_max if global_max is None else max(global_max, b_max)
                            )
                            ndvi64 = ndvi.astype(np.float64)
                            sum_val += float(ndvi64.sum())
                            sum_sq += float((ndvi64 * ndvi64).sum())

                            h, _ = np.histogram(
                                ndvi, bins=hist_bins, range=(-1.0, 1.0)
                            )
                            hist += h

                            for cls_name, lo, hi, _ in NDVI_CLASSES:
                                class_counts[cls_name] += int(
                                    np.count_nonzero((ndvi >= lo) & (ndvi < hi))
                                )

                    dst.write(out, 1, window=window)

        if valid_count == 0:
            raise ValueError("No valid pixels found to compute NDVI.")

        mean_val = sum_val / valid_count
        variance = max(0.0, (sum_sq / valid_count) - (mean_val * mean_val))
        std_val = float(np.sqrt(variance))

        # Histogram-based median (resolution 0.001)
        cumulative = np.cumsum(hist)
        median_bin = int(np.searchsorted(cumulative, valid_count / 2.0))
        median_bin = min(median_bin, hist_bins - 1)
        edges = np.linspace(-1.0, 1.0, hist_bins + 1)
        median_val = float((edges[median_bin] + edges[median_bin + 1]) / 2.0)

        class_breakdown = []
        for cls_name, _, _, rng_label in NDVI_CLASSES:
            count = class_counts[cls_name]
            pct = (count / valid_count) * 100.0
            area_km2 = round(count * pixel_area_km2, 4) if pixel_area_km2 else None
            class_breakdown.append({
                "class": cls_name,
                "ndvi_range": rng_label,
                "pixel_count": count,
                "percentage": round(pct, 2),
                "area_km2": area_km2,
            })

        veg_count = (
            class_counts["Sparse Vegetation"]
            + class_counts["Moderate Vegetation"]
            + class_counts["Dense Vegetation"]
        )
        veg_pct = round((veg_count / valid_count) * 100.0, 2)
        veg_area_km2 = round(veg_count * pixel_area_km2, 4) if pixel_area_km2 else None

        stats = {
            "width": width,
            "height": height,
            "crs": str(crs),
            "resolution_x": res_x,
            "resolution_y": res_y,
            "total_pixels": total_pixels,
            "valid_pixels": valid_count,
            "invalid_pixels": total_pixels - valid_count,
            "valid_percentage": round((valid_count / total_pixels) * 100.0, 2),
            "minimum": round(global_min, 4),
            "maximum": round(global_max, 4),
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "median": round(median_val, 4),
            "vegetated_percentage": veg_pct,
            "vegetated_area_km2": veg_area_km2,
            "total_valid_area_km2": (
                round(valid_count * pixel_area_km2, 4) if pixel_area_km2 else None
            ),
            "area_units": "km2" if is_projected else "unavailable (non-projected CRS)",
        }

        return ndvi_tif, stats, class_breakdown

    finally:
        red_src.close()
        if nir_src is not red_src:
            nir_src.close()


# ==========================================
# CREATE QUICKLOOK PNG
# ==========================================

def create_ndvi_quicklook(ndvi_tif, stats):
    with rasterio.open(ndvi_tif) as src:
        scale = min(1.0, 2000.0 / src.width, 2000.0 / src.height)
        height = max(1, int(src.height * scale))
        width = max(1, int(src.width * scale))

        data = src.read(
            1,
            out_shape=(height, width),
            resampling=Resampling.nearest,
        ).astype(np.float32)

    masked = np.ma.masked_where(
        (data == NODATA_VALUE) | (~np.isfinite(data)),
        data,
    )

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#1a1a1a")

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(masked, cmap=cmap, vmin=-0.2, vmax=0.85)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("NDVI  ((NIR - RED) / (NIR + RED))", fontsize=11)

    ax.set_title(
        f"NDVI Analysis  |  Mean: {stats['mean']:.3f}  |  "
        f"Vegetated (NDVI >= 0.2): {stats['vegetated_percentage']:.1f}%",
        fontsize=13,
        pad=12,
    )
    ax.axis("off")

    output_path = NDVI_DIR / "LISS3_NDVI.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return output_path


# ==========================================
# SAVE REPORTS
# ==========================================

def save_reports(inputs, ndvi_tif, quicklook_png, stats, class_breakdown):
    csv_path = NDVI_DIR / "NDVI_SUMMARY.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class",
                "ndvi_range",
                "pixel_count",
                "percentage",
                "area_km2",
            ],
        )
        writer.writeheader()
        writer.writerows(class_breakdown)

    report = {
        "satellite": "Resourcesat-2",
        "sensor": "LISS-3",
        "module": "NDVI Analysis",
        "formula": "(NIR - RED) / (NIR + RED)",
        "inputs": {
            "mode": inputs["mode"],
            "red_file": str(inputs["red_path"]),
            "red_band": inputs["red_band"],
            "nir_file": str(inputs["nir_path"]),
            "nir_band": inputs["nir_band"],
            "source_label": inputs["source_label"],
        },
        "statistics": stats,
        "land_cover_classes": class_breakdown,
        "outputs": {
            "ndvi_geotiff": str(ndvi_tif),
            "quicklook_png": str(quicklook_png),
            "summary_csv": str(csv_path),
        },
        "status": "SUCCESS",
        "note": (
            "Uniform multiplicative scale factors cancel in the NDVI ratio. "
            "Pixels where RED=0 and NIR=0 (background fill) are masked as nodata. "
            "Verify band assignments and atmospheric correction level in product metadata."
        ),
    }

    json_path = NDVI_DIR / "NDVI_REPORT.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return csv_path, json_path, report


# ==========================================
# PUBLIC ENTRYPOINT
# ==========================================

def run_ndvi(
    red_file=None,
    nir_file=None,
    stack_file=None,
    red_band=None,
    nir_band=None,
):
    print("\n================================")
    print(" NDVI ANALYSIS AGENT")
    print("================================")

    inputs = resolve_ndvi_inputs(
        red_file=red_file,
        nir_file=nir_file,
        stack_file=stack_file,
        red_band=red_band,
        nir_band=nir_band,
    )
    print("Using inputs:", inputs["source_label"])

    print("\nComputing NDVI raster...")
    ndvi_tif, stats, class_breakdown = compute_ndvi(inputs)

    print("Creating NDVI quicklook PNG...")
    quicklook_png = create_ndvi_quicklook(ndvi_tif, stats)

    print("Saving NDVI reports...")
    csv_path, json_path, report = save_reports(
        inputs, ndvi_tif, quicklook_png, stats, class_breakdown
    )

    print("\n================================")
    print(" NDVI ANALYSIS COMPLETED")
    print("================================")
    print(f"Mean NDVI: {stats['mean']}  (Min: {stats['minimum']}, Max: {stats['maximum']})")
    print(f"Vegetated (NDVI >= 0.2): {stats['vegetated_percentage']}%")
    print("NDVI GeoTIFF:", ndvi_tif)
    print("Quicklook PNG:", quicklook_png)
    print("Summary CSV:", csv_path)
    print("Report JSON:", json_path)

    return report


def main():
    run_ndvi()


# ==========================================
# CLIPPED AOI NDVI COMPUTATION
# ==========================================

def compute_ndvi_for_aoi(
    aoi_gdf,
    aoi_name,
    red_file=None,
    nir_file=None,
    stack_file=None,
    red_band=None,
    nir_band=None,
):
    """
    Clip RED and NIR rasters to a vector AOI polygon and compute NDVI strictly
    within the clipped AOI boundary.
    """
    inputs = resolve_ndvi_inputs(
        red_file=red_file,
        nir_file=nir_file,
        stack_file=stack_file,
        red_band=red_band,
        nir_band=nir_band,
    )

    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(aoi_name).strip()).strip("_").upper() or "AOI"

    red_src = rasterio.open(inputs["red_path"])
    nir_src = (
        red_src
        if inputs["red_path"] == inputs["nir_path"]
        else rasterio.open(inputs["nir_path"])
    )

    try:
        if red_src.crs is None or nir_src.crs is None:
            raise ValueError("Missing CRS in RED or NIR raster.")

        if red_src is not nir_src:
            aligned = (
                red_src.width == nir_src.width
                and red_src.height == nir_src.height
                and red_src.crs == nir_src.crs
                and red_src.transform == nir_src.transform
            )
            if not aligned:
                raise ValueError("RED and NIR rasters are not spatially aligned.")

        if aoi_gdf.crs is None:
            raise ValueError("AOI vector geometry has no CRS defined.")

        aoi_proj = aoi_gdf.to_crs(red_src.crs).copy()
        aoi_proj["geometry"] = aoi_proj.geometry.apply(force_2d)
        aoi_proj = aoi_proj[aoi_proj.geometry.notna() & (~aoi_proj.geometry.is_empty)]

        poly_shapes = [
            mapping(g)
            for g in aoi_proj.geometry
            if g.geom_type in ("Polygon", "MultiPolygon")
        ]
        if not poly_shapes:
            raise ValueError("AOI must contain Polygon or MultiPolygon geometries.")

        raster_poly = box(*red_src.bounds)
        union_geom = aoi_proj.geometry.union_all()
        if not union_geom.intersects(raster_poly):
            raise ValueError(
                f"AOI '{aoi_name}' does not overlap the satellite scene extent."
            )

        # Clip RED and NIR directly to AOI polygon
        red_nodata = red_src.nodata
        nir_nodata = nir_src.nodata

        red_arr, out_transform = rasterio_mask(
            red_src,
            poly_shapes,
            indexes=inputs["red_band"],
            crop=True,
            filled=True,
            nodata=np.nan if np.issubdtype(np.dtype(red_src.dtypes[0]), np.floating) else 0,
        )
        nir_arr, nir_transform = rasterio_mask(
            nir_src,
            poly_shapes,
            indexes=inputs["nir_band"],
            crop=True,
            filled=True,
            nodata=np.nan if np.issubdtype(np.dtype(nir_src.dtypes[0]), np.floating) else 0,
        )

        # Also get boolean mask strictly inside AOI polygon (outside=True)
        inside_mask_arr, _ = rasterio_mask(
            red_src,
            poly_shapes,
            indexes=inputs["red_band"],
            crop=True,
            filled=False,
        )
        outside_aoi = np.ma.getmaskarray(inside_mask_arr)

        red = red_arr.astype(np.float32)
        nir = nir_arr.astype(np.float32)

        if red.shape != nir.shape:
            # Handle rare 1px rounding difference if separate files
            min_h = min(red.shape[0], nir.shape[0])
            min_w = min(red.shape[1], nir.shape[1])
            red = red[:min_h, :min_w]
            nir = nir[:min_h, :min_w]
            outside_aoi = outside_aoi[:min_h, :min_w]

        valid_mask = (
            (~outside_aoi)
            & np.isfinite(red)
            & np.isfinite(nir)
            & ~((red == 0) & (nir == 0))
        )
        if red_nodata is not None and np.isfinite(red_nodata):
            valid_mask &= (red != float(red_nodata))
        if nir_nodata is not None and np.isfinite(nir_nodata):
            valid_mask &= (nir != float(nir_nodata))

        denom = nir + red
        valid_mask &= (denom != 0)

        out = np.full(red.shape, NODATA_VALUE, dtype=np.float32)
        if not np.any(valid_mask):
            raise ValueError(
                f"No valid pixels found inside AOI '{aoi_name}' after masking."
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi_vals = (nir[valid_mask] - red[valid_mask]) / denom[valid_mask]
        finite_ndvi = np.isfinite(ndvi_vals)
        ndvi_vals = np.clip(ndvi_vals[finite_ndvi], -1.0, 1.0)

        target_mask = valid_mask.copy()
        if not np.all(finite_ndvi):
            target_mask[valid_mask] = finite_ndvi
        out[target_mask] = ndvi_vals

        valid_count = int(ndvi_vals.size)
        if valid_count == 0:
            raise ValueError(f"No valid NDVI pixels inside AOI '{aoi_name}'.")

        out_h, out_w = out.shape
        res_x = abs(out_transform.a)
        res_y = abs(out_transform.e)
        is_projected = bool(red_src.crs.is_projected)
        pixel_area_km2 = (res_x * res_y) / 1_000_000.0 if is_projected else None

        ndvi_tif = NDVI_DIR / f"CLIPPED_{safe_name}_NDVI.tif"
        profile = red_src.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            height=out_h,
            width=out_w,
            transform=out_transform,
            dtype="float32",
            nodata=NODATA_VALUE,
            compress="deflate",
            predictor=3,
        )
        if min(out_h, out_w) >= 256:
            profile.update(tiled=True, blockxsize=256, blockysize=256)
        else:
            profile.pop("tiled", None)
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        with rasterio.open(ndvi_tif, "w", **profile) as dst:
            dst.write(out, 1)
            dst.set_band_description(1, "NDVI")

        ndvi64 = ndvi_vals.astype(np.float64)
        mean_val = float(ndvi64.mean())
        std_val = float(ndvi64.std())
        median_val = float(np.median(ndvi_vals))
        min_val = float(ndvi_vals.min())
        max_val = float(ndvi_vals.max())

        class_breakdown = []
        veg_count = 0
        for cls_name, lo, hi, rng_label in NDVI_CLASSES:
            count = int(np.count_nonzero((ndvi_vals >= lo) & (ndvi_vals < hi)))
            if lo >= 0.2:
                veg_count += count
            pct = (count / valid_count) * 100.0
            area_km2 = round(count * pixel_area_km2, 4) if pixel_area_km2 else None
            class_breakdown.append({
                "class": cls_name,
                "ndvi_range": rng_label,
                "pixel_count": count,
                "percentage": round(pct, 2),
                "area_km2": area_km2,
            })

        veg_pct = round((veg_count / valid_count) * 100.0, 2)
        veg_area_km2 = round(veg_count * pixel_area_km2, 4) if pixel_area_km2 else None

        stats = {
            "width": int(out_w),
            "height": int(out_h),
            "crs": str(red_src.crs),
            "resolution_x": res_x,
            "resolution_y": res_y,
            "total_pixels": int(out_h * out_w),
            "valid_pixels": valid_count,
            "invalid_pixels": int(out_h * out_w - valid_count),
            "valid_percentage": round((valid_count / (out_h * out_w)) * 100.0, 2),
            "minimum": round(min_val, 4),
            "maximum": round(max_val, 4),
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "median": round(median_val, 4),
            "vegetated_percentage": veg_pct,
            "vegetated_area_km2": veg_area_km2,
            "total_valid_area_km2": (
                round(valid_count * pixel_area_km2, 4) if pixel_area_km2 else None
            ),
            "area_units": "km2" if is_projected else "unavailable (non-projected CRS)",
        }

        # Render AOI NDVI quicklook PNG
        masked = np.ma.masked_where((out == NODATA_VALUE) | (~np.isfinite(out)), out)
        cmap = plt.get_cmap("RdYlGn").copy()
        cmap.set_bad(color="#1a1a1a")

        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(masked, cmap=cmap, vmin=-0.2, vmax=0.85)
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        cbar.set_label("NDVI  ((NIR - RED) / (NIR + RED))", fontsize=11)
        ax.set_title(
            f"NDVI Analysis: {aoi_name}\n"
            f"Mean: {stats['mean']:.3f}  |  Median: {stats['median']:.3f}  |  "
            f"Vegetated (NDVI >= 0.2): {stats['vegetated_percentage']:.1f}%",
            fontsize=12,
            pad=12,
        )
        ax.axis("off")

        quicklook_png = NDVI_DIR / f"CLIPPED_{safe_name}_NDVI.png"
        fig.savefig(quicklook_png, dpi=180, bbox_inches="tight")
        plt.close(fig)

        csv_path = NDVI_DIR / f"CLIPPED_{safe_name}_NDVI_SUMMARY.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["class", "ndvi_range", "pixel_count", "percentage", "area_km2"],
            )
            writer.writeheader()
            writer.writerows(class_breakdown)

        report = {
            "satellite": "Resourcesat-2",
            "sensor": "LISS-3",
            "module": "Clipped AOI NDVI Analysis",
            "aoi_name": aoi_name,
            "formula": "(NIR - RED) / (NIR + RED)",
            "inputs": {
                "mode": inputs["mode"],
                "red_file": str(inputs["red_path"]),
                "red_band": inputs["red_band"],
                "nir_file": str(inputs["nir_path"]),
                "nir_band": inputs["nir_band"],
                "source_label": inputs["source_label"],
            },
            "statistics": stats,
            "land_cover_classes": class_breakdown,
            "outputs": {
                "ndvi_geotiff": str(ndvi_tif),
                "quicklook_png": str(quicklook_png),
                "summary_csv": str(csv_path),
            },
            "status": "SUCCESS",
        }

        json_path = NDVI_DIR / f"CLIPPED_{safe_name}_NDVI_REPORT.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)

        return report

    finally:
        red_src.close()
        if nir_src is not red_src:
            nir_src.close()


if __name__ == "__main__":
    main()
