from pathlib import Path
import csv
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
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
INDICES_DIR = OUTPUT_DIR / "INDICES"
CONFIG_FILE = AGENT_DIR / "band_config.json"

INDICES_DIR.mkdir(parents=True, exist_ok=True)

NODATA_VALUE = -9999.0


# ==========================================
# SPECTRAL INDICES REGISTRY
# ==========================================

INDICES = {
    "NDVI": {
        "name": "Normalized Difference Vegetation Index",
        "formula": "(NIR - RED) / (NIR + RED)",
        "required_bands": ["RED", "NIR"],
        "needs_reflectance_scaling": False,
        "clamp": (-1.0, 1.0),
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.85,
        "use": "General vegetation vigor; saturates in dense canopies.",
        "classes": [
            ("Water / Non-Vegetation", -1.0, 0.0, "< 0.0"),
            ("Bare Soil / Built-up", 0.0, 0.2, "0.0 to 0.2"),
            ("Sparse Vegetation", 0.2, 0.4, "0.2 to 0.4"),
            ("Moderate Vegetation", 0.4, 0.6, "0.4 to 0.6"),
            ("Dense Vegetation", 0.6, 1.0001, ">= 0.6"),
        ],
    },
    "EVI": {
        "name": "Enhanced Vegetation Index",
        "formula": "2.5 * (NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1)",
        "required_bands": ["BLUE", "RED", "NIR"],
        "needs_reflectance_scaling": True,
        "clamp": (-1.0, 1.0),
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.9,
        "use": "High-biomass forests/crops; reduces soil and atmospheric bias (requires BLUE band).",
        "classes": [
            ("Non-Vegetation / Water", -1.0, 0.0, "< 0.0"),
            ("Bare Soil / Urban", 0.0, 0.2, "0.0 to 0.2"),
            ("Sparse Vegetation", 0.2, 0.4, "0.2 to 0.4"),
            ("Moderate Biomass", 0.4, 0.6, "0.4 to 0.6"),
            ("High Biomass / Dense Canopy", 0.6, 1.0001, ">= 0.6"),
        ],
    },
    "SAVI": {
        "name": "Soil-Adjusted Vegetation Index (L=0.5)",
        "formula": "((NIR - RED) / (NIR + RED + 0.5)) * 1.5",
        "required_bands": ["RED", "NIR"],
        "needs_reflectance_scaling": True,
        "clamp": (-1.5, 1.5),
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.85,
        "use": "Sparse canopy / semi-arid areas where bright soil leaks into NDVI (L=0.5).",
        "classes": [
            ("Water / Non-Vegetation", -1.5, 0.0, "< 0.0"),
            ("Bare Soil / Built-up", 0.0, 0.2, "0.0 to 0.2"),
            ("Sparse Vegetation", 0.2, 0.4, "0.2 to 0.4"),
            ("Moderate Vegetation", 0.4, 0.6, "0.4 to 0.6"),
            ("Dense Vegetation", 0.6, 1.5001, ">= 0.6"),
        ],
    },
    "NDWI": {
        "name": "Normalized Difference Water Index (McFeeters)",
        "formula": "(GREEN - NIR) / (GREEN + NIR)",
        "required_bands": ["GREEN", "NIR"],
        "needs_reflectance_scaling": False,
        "clamp": (-1.0, 1.0),
        "cmap": "RdYlBu",
        "vmin": -0.8,
        "vmax": 0.6,
        "use": "Open water detection (note: NIR-SWIR canopy moisture is usually NDMI).",
        "classes": [
            ("Dense Vegetation / Dry Land", -1.0, -0.3, "< -0.3"),
            ("Land / Moderate Veg", -0.3, 0.0, "-0.3 to 0.0"),
            ("Wet Soil / Moist Surface", 0.0, 0.2, "0.0 to 0.2"),
            ("Open Water", 0.2, 1.0001, ">= 0.2"),
        ],
    },
    "MNDWI": {
        "name": "Modified Normalized Difference Water Index",
        "formula": "(GREEN - SWIR1) / (GREEN + SWIR1)",
        "required_bands": ["GREEN", "SWIR1"],
        "needs_reflectance_scaling": False,
        "clamp": (-1.0, 1.0),
        "cmap": "RdYlBu",
        "vmin": -0.8,
        "vmax": 0.7,
        "use": "Urban and sedimented water; suppresses built-up noise better than NDWI.",
        "classes": [
            ("Dry Land / Vegetation", -1.0, -0.2, "< -0.2"),
            ("Mixed / Built-up", -0.2, 0.0, "-0.2 to 0.0"),
            ("Wet / Shallow Water", 0.0, 0.2, "0.0 to 0.2"),
            ("Open Water", 0.2, 1.0001, ">= 0.2"),
        ],
    },
    "NDBI": {
        "name": "Normalized Difference Built-up Index",
        "formula": "(SWIR1 - NIR) / (SWIR1 + NIR)",
        "required_bands": ["SWIR1", "NIR"],
        "needs_reflectance_scaling": False,
        "clamp": (-1.0, 1.0),
        "cmap": "coolwarm",
        "vmin": -0.6,
        "vmax": 0.5,
        "use": "Built-up / urban areas; can spike over bare soil or water so verify with NDVI/MNDWI.",
        "classes": [
            ("Dense Vegetation", -1.0, -0.2, "< -0.2"),
            ("Sparse Veg / Mixed", -0.2, 0.0, "-0.2 to 0.0"),
            ("Low-Density Built-up / Bare", 0.0, 0.2, "0.0 to 0.2"),
            ("High-Density Built-up / Bare", 0.2, 1.0001, ">= 0.2"),
        ],
    },
    "NBR": {
        "name": "Normalized Burn Ratio",
        "formula": "(NIR - SWIR2) / (NIR + SWIR2)",
        "required_bands": ["NIR", "SWIR2"],
        "needs_reflectance_scaling": False,
        "clamp": (-1.0, 1.0),
        "cmap": "RdYlGn",
        "vmin": -0.5,
        "vmax": 0.9,
        "use": "Fire scars & burn severity (compare pre- vs post-fire as dNBR; requires SWIR2 band).",
        "classes": [
            ("Burned / Bare / Water", -1.0, 0.1, "< 0.1"),
            ("Low Regrowth / Sparse", 0.1, 0.27, "0.10 to 0.27"),
            ("Moderate Vegetation", 0.27, 0.66, "0.27 to 0.66"),
            ("Healthy / Unburned Canopy", 0.66, 1.0001, ">= 0.66"),
        ],
    },
    "MSI": {
        "name": "Moisture Stress Index",
        "formula": "SWIR1 / NIR",
        "required_bands": ["SWIR1", "NIR"],
        "needs_reflectance_scaling": False,
        "clamp": (0.0, 5.0),
        "cmap": "YlOrRd",
        "vmin": 0.2,
        "vmax": 2.5,
        "use": "Canopy leaf moisture stress (higher values = drier / more stressed vegetation).",
        "classes": [
            ("High Moisture / Dense Canopy", 0.0, 0.8, "< 0.8"),
            ("Moderate Moisture", 0.8, 1.2, "0.8 to 1.2"),
            ("Mild Moisture Stress", 1.2, 1.6, "1.2 to 1.6"),
            ("High Stress / Bare / Dry", 1.6, 5.0001, ">= 1.6"),
        ],
    },
    "NDSI": {
        "name": "Normalized Difference Snow Index",
        "formula": "(GREEN - SWIR1) / (GREEN + SWIR1)",
        "required_bands": ["GREEN", "SWIR1"],
        "needs_reflectance_scaling": False,
        "clamp": (-1.0, 1.0),
        "cmap": "PuBu",
        "vmin": -0.5,
        "vmax": 0.8,
        "use": "Snow cover mapping (threshold typically >= 0.4; open water can also score positive).",
        "classes": [
            ("No Snow", -1.0, 0.0, "< 0.0"),
            ("Low / Water / Mixed", 0.0, 0.4, "0.0 to 0.4"),
            ("Potential Snow / Ice", 0.4, 1.0001, ">= 0.4"),
        ],
    },
}

SENSOR_BAND_CHEATSHEET = {
    "Sentinel-2 (MSI)": {
        "BLUE": "B2", "GREEN": "B3", "RED": "B4", "NIR": "B8", "SWIR1": "B11", "SWIR2": "B12"
    },
    "Landsat 8/9 (OLI)": {
        "BLUE": "B2", "GREEN": "B3", "RED": "B4", "NIR": "B5", "SWIR1": "B6", "SWIR2": "B7"
    },
    "Resourcesat-2 (LISS-3)": {
        "BLUE": None, "GREEN": "B2", "RED": "B3", "NIR": "B4", "SWIR1": "B5", "SWIR2": None
    },
}


# ==========================================
# BAND RESOLUTION & SCALING
# ==========================================

def _load_json(path):
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _detect_liss3_scale_factor():
    meta_path = DATA_DIR / "BAND_META.txt"
    if meta_path.exists():
        try:
            text = meta_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"ScaleFactor\s*=\s*([0-9.eE+-]+)", text)
            if m:
                return float(m.group(1))
        except Exception:
            pass
    return 0.0001


def _norm_band_name(name):
    s = re.sub(r"[^a-z0-9]", "", str(name or "").lower())
    if s in ("blue", "b2blue"):
        return "BLUE"
    if s in ("green",):
        return "GREEN"
    if s in ("red",):
        return "RED"
    if s in ("nir", "nearinfrared"):
        return "NIR"
    if s in ("swir1", "swir"):
        return "SWIR1"
    if s in ("swir2",):
        return "SWIR2"
    return None


def get_available_band_sources(raster_path=None):
    """
    Return dict mapping logical band name ('BLUE','GREEN','RED','NIR','SWIR1','SWIR2')
    to (Path, 1-based band_index).

    Works for:
    - 6-band GEE GeoTIFFs (BLUE, GREEN, RED, NIR, SWIR1, SWIR2)
    - 4-band LISS-3 preprocessed stack (GREEN, RED, NIR, SWIR1)
    - Separate LISS-3 single-band files via agent/band_config.json
    """
    sources = {}

    if raster_path is not None:
        rpath = Path(raster_path)
        if not rpath.exists():
            raise FileNotFoundError(f"Raster file not found: {rpath}")
        with rasterio.open(rpath) as src:
            for idx in range(1, src.count + 1):
                desc = src.descriptions[idx - 1]
                role = _norm_band_name(desc)
                if role and role not in sources:
                    sources[role] = (rpath, idx)
            # Fallback if descriptions weren't stamped
            if not sources:
                if src.count == 6:
                    for idx, role in enumerate(["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"], 1):
                        sources[role] = (rpath, idx)
                elif src.count == 4:
                    for idx, role in enumerate(["GREEN", "RED", "NIR", "SWIR1"], 1):
                        sources[role] = (rpath, idx)
        return sources

    # Default: prefer separate local LISS-3 bands from band_config.json
    cfg = _load_json(CONFIG_FILE)
    if cfg:
        mapping_keys = {"BLUE": "BLUE", "GREEN": "GREEN", "RED": "RED", "NIR": "NIR", "SWIR": "SWIR1", "SWIR1": "SWIR1", "SWIR2": "SWIR2"}
        for cfg_key, role in mapping_keys.items():
            fname = cfg.get(cfg_key)
            if fname and role not in sources:
                p = DATA_DIR / fname
                if p.exists():
                    sources[role] = (p, 1)

    if sources:
        return sources

    # Fallback: preprocessed stack
    stack = OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif"
    if stack.exists():
        return get_available_band_sources(stack)

    return sources


def available_indices_for_bands(band_names):
    bset = set(band_names)
    return [
        idx_name
        for idx_name, meta in INDICES.items()
        if all(b in bset for b in meta["required_bands"])
    ]


def _apply_formula(index_name, arrays):
    """Compute spectral index array safely from float32 reflectance/radiance arrays."""
    idx = index_name.upper()
    with np.errstate(divide="ignore", invalid="ignore"):
        if idx == "NDVI":
            r, n = arrays["RED"], arrays["NIR"]
            return (n - r) / (n + r)
        if idx == "EVI":
            b, r, n = arrays["BLUE"], arrays["RED"], arrays["NIR"]
            return 2.5 * (n - r) / (n + 6.0 * r - 7.5 * b + 1.0)
        if idx == "SAVI":
            r, n = arrays["RED"], arrays["NIR"]
            return ((n - r) / (n + r + 0.5)) * 1.5
        if idx == "NDWI":
            g, n = arrays["GREEN"], arrays["NIR"]
            return (g - n) / (g + n)
        if idx == "MNDWI":
            g, s1 = arrays["GREEN"], arrays["SWIR1"]
            return (g - s1) / (g + s1)
        if idx == "NDBI":
            s1, n = arrays["SWIR1"], arrays["NIR"]
            return (s1 - n) / (s1 + n)
        if idx == "NBR":
            n, s2 = arrays["NIR"], arrays["SWIR2"]
            return (n - s2) / (n + s2)
        if idx == "MSI":
            s1, n = arrays["SWIR1"], arrays["NIR"]
            return np.where(n > 0, s1 / n, np.nan)
        if idx == "NDSI":
            g, s1 = arrays["GREEN"], arrays["SWIR1"]
            return (g - s1) / (g + s1)
    raise ValueError(f"Unsupported spectral index: {index_name}")


def _needs_auto_scale(sample_arr):
    valid = sample_arr[np.isfinite(sample_arr) & (sample_arr > 0)]
    if valid.size == 0:
        return False
    return float(np.median(valid)) > 2.0


def _compute_stats_and_classes(vals, meta, pixel_area_km2):
    valid_count = int(vals.size)
    vals64 = vals.astype(np.float64)
    mean_val = float(vals64.mean())
    std_val = float(vals64.std())
    min_val = float(vals.min())
    max_val = float(vals.max())

    # Exact median if manageable size, else histogram-based
    if valid_count <= 8_000_000:
        median_val = float(np.median(vals))
    else:
        lo, hi = meta["clamp"]
        h, edges = np.histogram(vals, bins=2000, range=(lo, hi))
        cbin = min(int(np.searchsorted(np.cumsum(h), valid_count / 2.0)), 1999)
        median_val = float((edges[cbin] + edges[cbin + 1]) / 2.0)

    classes = []
    for cls_name, lo, hi, rng_label in meta["classes"]:
        cnt = int(np.count_nonzero((vals >= lo) & (vals < hi)))
        pct = (cnt / valid_count) * 100.0
        area_km2 = round(cnt * pixel_area_km2, 4) if pixel_area_km2 else None
        classes.append({
            "class": cls_name,
            "range": rng_label,
            "pixel_count": cnt,
            "percentage": round(pct, 2),
            "area_km2": area_km2,
        })

    return {
        "valid_pixels": valid_count,
        "minimum": round(min_val, 4),
        "maximum": round(max_val, 4),
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "median": round(median_val, 4),
        "total_valid_area_km2": (
            round(valid_count * pixel_area_km2, 4) if pixel_area_km2 else None
        ),
    }, classes


def _save_index_quicklook(out_array, index_name, meta, stats, out_png, tag_label):
    masked = np.ma.masked_where(
        (out_array == NODATA_VALUE) | (~np.isfinite(out_array)),
        out_array,
    )
    cmap = plt.get_cmap(meta["cmap"]).copy()
    cmap.set_bad(color="#1a1a1a")

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(masked, cmap=cmap, vmin=meta["vmin"], vmax=meta["vmax"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label(f"{index_name}  ({meta['formula']})", fontsize=10)

    ax.set_title(
        f"{index_name} — {tag_label}\n"
        f"Mean: {stats['mean']:.3f}  |  Median: {stats['median']:.3f}  |  "
        f"Range: [{stats['minimum']:.2f}, {stats['maximum']:.2f}]",
        fontsize=12,
        pad=12,
    )
    ax.axis("off")
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ==========================================
# COMPUTE ONE OR MULTIPLE INDICES
# ==========================================

def compute_index(
    index_name,
    raster_path=None,
    aoi_gdf=None,
    tag_name="SCENE",
    band_sources=None,
):
    """
    Compute a single spectral index over either a full raster scene or clipped
    strictly to `aoi_gdf`.
    """
    index_name = index_name.upper().strip()
    if index_name not in INDICES:
        raise ValueError(f"Unknown index '{index_name}'. Available: {list(INDICES)}")

    meta = INDICES[index_name]
    sources = band_sources if band_sources is not None else get_available_band_sources(raster_path)

    missing = [b for b in meta["required_bands"] if b not in sources]
    if missing:
        raise ValueError(
            f"{index_name} requires band(s) {missing}, which are not available in this dataset. "
            f"Available bands: {sorted(sources.keys())}. "
            "(Tip: Download Sentinel-2 or Landsat 8/9 from GEE for all 6 bands including BLUE and SWIR2.)"
        )

    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(tag_name).strip()).strip("_").upper() or "SCENE"

    # Open unique raster files once
    opened = {}
    try:
        for bname in meta["required_bands"]:
            p, _ = sources[bname]
            if str(p) not in opened:
                opened[str(p)] = rasterio.open(p)

        ref_path, ref_band = sources[meta["required_bands"][0]]
        ref_src = opened[str(ref_path)]
        if ref_src.crs is None:
            raise ValueError(f"Missing CRS in {ref_path.name}.")

        # Verify alignment if multiple files
        for bname in meta["required_bands"]:
            p, _ = sources[bname]
            src = opened[str(p)]
            if src is not ref_src:
                if (
                    src.width != ref_src.width
                    or src.height != ref_src.height
                    or src.crs != ref_src.crs
                    or src.transform != ref_src.transform
                ):
                    raise ValueError(f"Band {bname} ({p.name}) is not spatially aligned with {ref_path.name}.")

        out_tif = INDICES_DIR / f"{safe_tag}_{index_name}.tif"
        out_png = INDICES_DIR / f"{safe_tag}_{index_name}.png"
        out_json = INDICES_DIR / f"{safe_tag}_{index_name}_REPORT.json"

        lo_clamp, hi_clamp = meta["clamp"]
        scale_factor_applied = 1.0

        if aoi_gdf is not None:
            if aoi_gdf.crs is None:
                raise ValueError("AOI vector has no CRS defined.")
            aoi_proj = aoi_gdf.to_crs(ref_src.crs).copy()
            aoi_proj["geometry"] = aoi_proj.geometry.apply(force_2d)
            poly_shapes = [
                mapping(g)
                for g in aoi_proj.geometry
                if g is not None and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")
            ]
            if not poly_shapes:
                raise ValueError("AOI must contain Polygon/MultiPolygon geometries.")

            raster_poly = box(*ref_src.bounds)
            if not aoi_proj.geometry.union_all().intersects(raster_poly):
                raise ValueError(f"AOI '{tag_name}' does not overlap {ref_path.name}.")

            arrays = {}
            outside_aoi = None
            out_transform = None

            for bname in meta["required_bands"]:
                p, bidx = sources[bname]
                src = opened[str(p)]
                nodata_fill = np.nan if np.issubdtype(np.dtype(src.dtypes[0]), np.floating) else 0
                arr, tform = rasterio_mask(
                    src, poly_shapes, indexes=bidx, crop=True, filled=True, nodata=nodata_fill
                )
                if out_transform is None:
                    out_transform = tform
                    ma_arr, _ = rasterio_mask(src, poly_shapes, indexes=bidx, crop=True, filled=False)
                    outside_aoi = np.ma.getmaskarray(ma_arr)
                arr_f = arr.astype(np.float32)
                if src.nodata is not None and np.isfinite(src.nodata):
                    arr_f = np.where(arr_f == float(src.nodata), np.nan, arr_f)
                arrays[bname] = arr_f

            # Harmonize rare 1px rounding differences
            min_h = min(a.shape[0] for a in arrays.values())
            min_w = min(a.shape[1] for a in arrays.values())
            outside_aoi = outside_aoi[:min_h, :min_w]
            arrays = {k: v[:min_h, :min_w] for k, v in arrays.items()}

            valid_mask = ~outside_aoi
            all_zero = np.ones((min_h, min_w), dtype=bool)
            for a in arrays.values():
                valid_mask &= np.isfinite(a)
                all_zero &= (a == 0)
            valid_mask &= ~all_zero

            if meta["needs_reflectance_scaling"]:
                first_arr = arrays[meta["required_bands"][0]]
                if _needs_auto_scale(first_arr[valid_mask]):
                    scale_factor_applied = _detect_liss3_scale_factor()
                    arrays = {k: v * scale_factor_applied for k, v in arrays.items()}

            out = np.full((min_h, min_w), NODATA_VALUE, dtype=np.float32)
            raw = _apply_formula(index_name, arrays)
            good = valid_mask & np.isfinite(raw)
            if not np.any(good):
                raise ValueError(f"No valid pixels inside AOI '{tag_name}' for {index_name}.")
            vals = np.clip(raw[good], lo_clamp, hi_clamp).astype(np.float32)
            out[good] = vals
            out_h, out_w = min_h, min_w

        else:
            # Full-scene streaming (or downsampled quicklook copy)
            out_h, out_w = ref_src.height, ref_src.width
            out_transform = ref_src.transform
            profile = ref_src.profile.copy()
            profile.update(
                driver="GTiff", count=1, dtype="float32", nodata=NODATA_VALUE,
                compress="deflate", predictor=3,
            )
            if min(out_h, out_w) >= 256:
                profile.update(tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
            else:
                profile.pop("tiled", None)
                profile.pop("blockxsize", None)
                profile.pop("blockysize", None)

            # Check scaling once on a small sample
            if meta["needs_reflectance_scaling"]:
                sample = ref_src.read(ref_band, out_shape=(min(256, out_h), min(256, out_w))).astype(np.float32)
                if ref_src.nodata is not None and np.isfinite(ref_src.nodata):
                    sample = np.where(sample == float(ref_src.nodata), np.nan, sample)
                if _needs_auto_scale(sample):
                    scale_factor_applied = _detect_liss3_scale_factor()

            tile_size = 512
            sample_vals = []
            valid_total = 0
            sum_val = 0.0
            sum_sq = 0.0
            g_min = None
            g_max = None
            hist = np.zeros(2000, dtype=np.int64)
            class_counts = {c[0]: 0 for c in meta["classes"]}

            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.set_band_description(1, index_name)
                for row_off in range(0, out_h, tile_size):
                    wh = min(tile_size, out_h - row_off)
                    for col_off in range(0, out_w, tile_size):
                        ww = min(tile_size, out_w - col_off)
                        win = Window(col_off, row_off, ww, wh)
                        arrays = {}
                        vmask = np.ones((wh, ww), dtype=bool)
                        all_zero = np.ones((wh, ww), dtype=bool)
                        for bname in meta["required_bands"]:
                            p, bidx = sources[bname]
                            src = opened[str(p)]
                            arr = src.read(bidx, window=win, masked=True)
                            af = np.asarray(arr.filled(np.nan), dtype=np.float32)
                            vmask &= np.isfinite(af)
                            all_zero &= (af == 0)
                            if scale_factor_applied != 1.0:
                                af = af * scale_factor_applied
                            arrays[bname] = af
                        vmask &= ~all_zero
                        tile_out = np.full((wh, ww), NODATA_VALUE, dtype=np.float32)
                        if np.any(vmask):
                            raw = _apply_formula(index_name, arrays)
                            good = vmask & np.isfinite(raw)
                            if np.any(good):
                                tv = np.clip(raw[good], lo_clamp, hi_clamp).astype(np.float32)
                                tile_out[good] = tv
                                valid_total += int(tv.size)
                                tv64 = tv.astype(np.float64)
                                sum_val += float(tv64.sum())
                                sum_sq += float((tv64 * tv64).sum())
                                g_min = float(tv.min()) if g_min is None else min(g_min, float(tv.min()))
                                g_max = float(tv.max()) if g_max is None else max(g_max, float(tv.max()))
                                h, _ = np.histogram(tv, bins=2000, range=(lo_clamp, hi_clamp))
                                hist += h
                                for cls_name, lo, hi, _ in meta["classes"]:
                                    class_counts[cls_name] += int(np.count_nonzero((tv >= lo) & (tv < hi)))
                        dst.write(tile_out, 1, window=win)

            if valid_total == 0:
                raise ValueError(f"No valid pixels found for {index_name}.")

            res_x, res_y = abs(out_transform.a), abs(out_transform.e)
            is_proj = bool(ref_src.crs.is_projected)
            px_km2 = (res_x * res_y) / 1_000_000.0 if is_proj else None
            mean_v = sum_val / valid_total
            std_v = float(np.sqrt(max(0.0, sum_sq / valid_total - mean_v * mean_v)))
            cbin = min(int(np.searchsorted(np.cumsum(hist), valid_total / 2.0)), 1999)
            edges = np.linspace(lo_clamp, hi_clamp, 2001)
            med_v = float((edges[cbin] + edges[cbin + 1]) / 2.0)

            stats = {
                "width": int(out_w),
                "height": int(out_h),
                "crs": str(ref_src.crs),
                "valid_pixels": valid_total,
                "minimum": round(g_min, 4),
                "maximum": round(g_max, 4),
                "mean": round(mean_v, 4),
                "std": round(std_v, 4),
                "median": round(med_v, 4),
                "total_valid_area_km2": round(valid_total * px_km2, 4) if px_km2 else None,
                "scale_factor_applied": scale_factor_applied,
            }
            classes = [
                {
                    "class": c[0],
                    "range": c[3],
                    "pixel_count": class_counts[c[0]],
                    "percentage": round((class_counts[c[0]] / valid_total) * 100.0, 2),
                    "area_km2": round(class_counts[c[0]] * px_km2, 4) if px_km2 else None,
                }
                for c in meta["classes"]
            ]

            with rasterio.open(out_tif) as src:
                sc = min(1.0, 1800.0 / src.width, 1800.0 / src.height)
                ql = src.read(
                    1,
                    out_shape=(max(1, int(src.height * sc)), max(1, int(src.width * sc))),
                    resampling=rasterio.enums.Resampling.nearest,
                ).astype(np.float32)
            _save_index_quicklook(ql, index_name, meta, stats, out_png, tag_name)

            report = {
                "index": index_name,
                "name": meta["name"],
                "formula": meta["formula"],
                "use": meta["use"],
                "bands_used": {b: f"{sources[b][0].name}:B{sources[b][1]}" for b in meta["required_bands"]},
                "tag": tag_name,
                "statistics": stats,
                "classes": classes,
                "outputs": {
                    "geotiff": str(out_tif),
                    "quicklook_png": str(out_png),
                    "report_json": str(out_json),
                },
                "status": "SUCCESS",
            }
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=4)
            return report

        # Write AOI GeoTIFF & stats
        res_x, res_y = abs(out_transform.a), abs(out_transform.e)
        is_proj = bool(ref_src.crs.is_projected)
        px_km2 = (res_x * res_y) / 1_000_000.0 if is_proj else None

        profile = ref_src.profile.copy()
        profile.update(
            driver="GTiff", count=1, height=out_h, width=out_w,
            transform=out_transform, dtype="float32", nodata=NODATA_VALUE,
            compress="deflate", predictor=3,
        )
        if min(out_h, out_w) >= 256:
            profile.update(tiled=True, blockxsize=256, blockysize=256)
        else:
            profile.pop("tiled", None)
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(out, 1)
            dst.set_band_description(1, index_name)

        stats, classes = _compute_stats_and_classes(vals, meta, px_km2)
        stats.update({
            "width": int(out_w),
            "height": int(out_h),
            "crs": str(ref_src.crs),
            "scale_factor_applied": scale_factor_applied,
        })

        _save_index_quicklook(out, index_name, meta, stats, out_png, tag_name)

        report = {
            "index": index_name,
            "name": meta["name"],
            "formula": meta["formula"],
            "use": meta["use"],
            "bands_used": {b: f"{sources[b][0].name}:B{sources[b][1]}" for b in meta["required_bands"]},
            "tag": tag_name,
            "statistics": stats,
            "classes": classes,
            "outputs": {
                "geotiff": str(out_tif),
                "quicklook_png": str(out_png),
                "report_json": str(out_json),
            },
            "status": "SUCCESS",
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)
        return report

    finally:
        for ds in opened.values():
            ds.close()


def compute_multiple_indices(
    index_names=None,
    raster_path=None,
    aoi_gdf=None,
    tag_name="SCENE",
):
    """Compute a list of spectral indices and write a combined summary CSV."""
    sources = get_available_band_sources(raster_path)
    if not sources:
        raise ValueError("No satellite bands found to compute spectral indices.")

    if not index_names:
        index_names = available_indices_for_bands(sources.keys())

    results = {}
    skipped = {}
    summary_rows = []

    for idx_name in index_names:
        idx_up = idx_name.upper().strip()
        try:
            rep = compute_index(
                idx_up,
                raster_path=raster_path,
                aoi_gdf=aoi_gdf,
                tag_name=tag_name,
                band_sources=sources,
            )
            results[idx_up] = rep
            st = rep["statistics"]
            summary_rows.append({
                "index": idx_up,
                "formula": rep["formula"],
                "mean": st["mean"],
                "median": st["median"],
                "std": st["std"],
                "min": st["minimum"],
                "max": st["maximum"],
                "valid_area_km2": st["total_valid_area_km2"],
                "scale_factor": st["scale_factor_applied"],
            })
        except Exception as err:
            skipped[idx_up] = str(err)

    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(tag_name).strip()).strip("_").upper() or "SCENE"
    csv_path = INDICES_DIR / f"{safe_tag}_ALL_INDICES_SUMMARY.csv"
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(csv_path, index=False, encoding="utf-8")

    return {
        "tag": tag_name,
        "available_bands": sorted(sources.keys()),
        "computed": results,
        "skipped": skipped,
        "summary_csv": str(csv_path) if summary_rows else None,
        "summary_rows": summary_rows,
    }


def extract_indices_from_prompt(prompt):
    """
    Extract requested spectral index names from a natural-language chat prompt.
    Returns (list_of_indices, wants_all: bool).
    """
    text = str(prompt or "").lower()
    if re.search(r"\b(all\s+indices|all\s+spectral|spectral\s+indices)\b", text):
        return list(INDICES.keys()), True

    found = []
    for idx_name in INDICES:
        if re.search(rf"\b{idx_name.lower()}\b", text):
            found.append(idx_name)
    return found, False
