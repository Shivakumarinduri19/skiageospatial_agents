"""
Independent Scientific Validation Module (GeoIntegrity).

Cross-validates AI-derived Dynamic World V1 LULC against independent
ESA WorldCover 10 m (ESA/WorldCover/v200, 2021) using harmonized macro
land-cover classes, reporting:
  - Pixel-level Overall Agreement (%) & Cohen's Kappa
  - Per-class area comparison (km2, %, absolute delta)
  - Tropical/seasonality disagreement caveats (never blindly treats
    temporal/resolution mismatch as error)
"""

from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agent import gee_agent

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs" / "GEOINTEGRITY"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ESA_WC_COLLECTION = "ESA/WorldCover/v200"
DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"

# Harmonized macro classes (0..7)
HARMONIZED_CLASSES = {
    0: "Water",
    1: "Trees",
    2: "Grass / Herb.",
    3: "Crops",
    4: "Shrub & Scrub",
    5: "Built Area",
    6: "Bare Ground",
    7: "Snow & Ice",
}

# Dynamic World (0..8) -> Harmonized (0..7); Flooded Veg (3) mapped to Grass/Herb (2)
DW_FROM = [0, 1, 2, 3, 4, 5, 6, 7, 8]
DW_TO = [0, 1, 2, 2, 3, 4, 5, 6, 7]

# ESA WorldCover (10..100) -> Harmonized (0..7)
# 10:Tree, 20:Shrub, 30:Grass, 40:Crop, 50:Built, 60:Bare, 70:Snow, 80:Water, 90:Wetland, 95:Mangrove, 100:Moss
ESA_FROM = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
ESA_TO = [1, 4, 2, 3, 5, 6, 7, 0, 2, 1, 2]


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_").upper() or "AOI"


def _cohens_kappa(conf_mat):
    n = conf_mat.sum()
    if n <= 0:
        return 0.0
    po = np.trace(conf_mat) / n
    row_sums = conf_mat.sum(axis=1)
    col_sums = conf_mat.sum(axis=0)
    pe = float(np.sum(row_sums * col_sums)) / float(n * n)
    if (1.0 - pe) <= 1e-12:
        return 1.0
    return round(float((po - pe) / (1.0 - pe)), 4)


def run_worldcover_cross_validation(
    aoi_gdf,
    aoi_name,
    dw_start="2026-09-23",
    dw_end="2026-12-22",
    scale=100,
    project_id=None,
):
    """
    Compare Dynamic World V1 mode composite against independent ESA WorldCover v200
    over `aoi_gdf` directly inside Google Earth Engine.
    """
    ee = gee_agent.init_gee(project_id=project_id)
    ee_geom, _ = gee_agent._gdf_to_ee_geometry(ee, aoi_gdf)
    safe = _safe(aoi_name)

    dw_col = (
        ee.ImageCollection(DW_COLLECTION)
        .filterBounds(ee_geom)
        .filterDate(dw_start, dw_end)
        .select("label")
    )
    n_dw = int(dw_col.size().getInfo())
    if n_dw == 0:
        raise ValueError(f"No Dynamic World scenes found for {aoi_name} in [{dw_start}, {dw_end}].")

    dw_mode = dw_col.mode().clip(ee_geom).remap(DW_FROM, DW_TO).rename("dw")
    esa_wc = (
        ee.ImageCollection(ESA_WC_COLLECTION)
        .filterBounds(ee_geom)
        .first()
        .select("Map")
        .clip(ee_geom)
        .remap(ESA_FROM, ESA_TO)
        .rename("esa")
    )

    # Pixel-level agreement & pair histogram for confusion matrix / Cohen's Kappa
    pair_code = dw_mode.multiply(10).add(esa_wc).rename("pair")
    hist_raw = pair_code.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=ee_geom,
        scale=scale,
        maxPixels=1e11,
        bestEffort=True,
    ).getInfo().get("pair", {}) or {}

    conf = np.zeros((8, 8), dtype=np.int64)
    for k, cnt in hist_raw.items():
        code = int(float(k))
        d_c, e_c = code // 10, code % 10
        if 0 <= d_c < 8 and 0 <= e_c < 8:
            conf[d_c, e_c] += int(round(float(cnt)))

    total_px = int(conf.sum())
    overall_acc = round(float(np.trace(conf) / max(1, total_px) * 100.0), 2)
    kappa = _cohens_kappa(conf)

    # Area stats per harmonized class (km2)
    def _class_areas(img, band_name):
        area_img = ee.Image.pixelArea().divide(1e6).addBands(img)
        res = area_img.reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName="cls"),
            geometry=ee_geom,
            scale=scale,
            maxPixels=1e11,
            bestEffort=True,
        ).getInfo().get("groups", []) or []
        return {int(g["cls"]): float(g["sum"]) for g in res}

    dw_areas = _class_areas(dw_mode, "dw")
    esa_areas = _class_areas(esa_wc, "esa")
    tot_dw = sum(dw_areas.values())
    tot_esa = sum(esa_areas.values())

    rows = []
    for cid, cname in HARMONIZED_CLASSES.items():
        da = dw_areas.get(cid, 0.0)
        ea = esa_areas.get(cid, 0.0)
        dp = (da / tot_dw * 100.0) if tot_dw > 0 else 0.0
        ep = (ea / tot_esa * 100.0) if tot_esa > 0 else 0.0
        rows.append({
            "class_id": cid,
            "class_name": cname,
            "dw_area_km2": round(da, 2),
            "esa_area_km2": round(ea, 2),
            "dw_pct": round(dp, 2),
            "esa_pct": round(ep, 2),
            "delta_pct": round(dp - ep, 2),
        })

    # Plot side-by-side class share comparison
    fig, ax = plt.subplots(figsize=(9.5, 5.0), facecolor="white")
    x = np.arange(len(rows))
    w = 0.36
    ax.bar(x - w / 2, [r["dw_pct"] for r in rows], w, label=f"Dynamic World V1 ({dw_start[:4]})", color="#10B981")
    ax.bar(x + w / 2, [r["esa_pct"] for r in rows], w, label="ESA WorldCover v200 (2021)", color="#38BDF8")
    ax.set_xticks(x)
    ax.set_xticklabels([r["class_name"] for r in rows], rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Area Share (%)")
    ax.set_title(
        f"Independent Validation: {aoi_name} — Agreement: {overall_acc:.1f}% | Kappa: {kappa:.3f}",
        fontweight="bold",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_png = OUT_DIR / f"INDEPENDENT_VALIDATION_{safe}.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    out_json = OUT_DIR / f"INDEPENDENT_VALIDATION_{safe}.json"
    out_csv = OUT_DIR / f"INDEPENDENT_VALIDATION_{safe}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")

    rep = {
        "module": "Independent Reference Validation (Dynamic World vs ESA WorldCover)",
        "aoi_name": aoi_name,
        "dw_collection": DW_COLLECTION,
        "dw_date_range": {"start": dw_start, "end": dw_end},
        "dw_scenes": n_dw,
        "reference_collection": ESA_WC_COLLECTION,
        "scale_meters": scale,
        "total_pixels_compared": total_px,
        "overall_agreement_pct": overall_acc,
        "cohens_kappa": kappa,
        "dw_total_km2": round(tot_dw, 2),
        "esa_total_km2": round(tot_esa, 2),
        "class_comparison": rows,
        "caveat": (
            "Temporal gap between 2021 ESA WorldCover v200 reference and near-real-time "
            "Dynamic World mode composite causes legitimate land-cover transitions (especially "
            "crops/shrub/built-up) that should not be interpreted solely as model error."
        ),
        "outputs": {"json": str(out_json), "csv": str(out_csv), "png": str(out_png)},
    }
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
