"""
Hyderabad Municipal Ground-Truth Trainer for Spatial Decision Intelligence.

Uses real municipal datasets from `hyderabad_data/`:
  - `hyd_micro_watersheds.geojson` (1,179 micro-watershed decision units)
  - `flood_locations_hyd.kml` (23 ground-truth urban flood hotspots)
  - `nallas_hyd.kml` (96 stormwater nallas) & `cannels_drains_hyd.kml` (3,960 drains)
  - `hyd_tanks_lakes.kml` (847 tanks/lakes)
  - `fire_stations_hyd.kml` (21 fire stations)

Calibrates non-negative MCDA weights using 5-fold cross-validation against
ground-truth flood locations, compares Baseline vs. Calibrated ROC-AUC and
Top-K% Hit Rates, and persists `outputs/DECISION/CALIBRATED_WEIGHTS.json`.
"""

from pathlib import Path
import json

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agent import decision_agent

BASE_DIR = Path(__file__).resolve().parent.parent
HYD_DIR = BASE_DIR / "hyderabad_data"
DECISION_DIR = BASE_DIR / "outputs" / "DECISION"
DECISION_DIR.mkdir(parents=True, exist_ok=True)
CALIBRATED_WEIGHTS_PATH = DECISION_DIR / "CALIBRATED_WEIGHTS.json"


def _roc_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Handle ties via average rank
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    for idx_u, cnt in enumerate(counts):
        if cnt > 1:
            mask = inv == idx_u
            ranks[mask] = ranks[mask].mean()
    sum_pos = ranks[pos].sum()
    return round(float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)), 4)


def _top_k_hit_rate(y_true, y_score, frac=0.20):
    k = max(1, int(np.ceil(len(y_true) * frac)))
    top_idx = np.argsort(-y_score)[:k]
    total_pos = max(1, int(np.sum(y_true)))
    return round(float(np.sum(np.asarray(y_true)[top_idx]) / total_pos * 100.0), 1)


def _fit_nonneg_logistic_weights(X, y, l2=1.0, steps=600, lr=0.25):
    """Fit non-negative simplex weights w >= 0, sum(w) = 1 via projected gradient descent."""
    n, d = X.shape
    w = np.full(d, 1.0 / d, dtype=np.float64)
    bias = -2.0
    pos_weight = max(1.0, (n - y.sum()) / max(1.0, y.sum()))
    sample_w = np.where(y == 1, pos_weight, 1.0)

    for _ in range(steps):
        logits = X @ w + bias
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        err = (probs - y) * sample_w
        grad_w = (X.T @ err) / n + l2 * (w - 1.0 / d)
        grad_b = float(err.mean())
        w = np.maximum(0.02, w - lr * grad_w)
        w = w / w.sum()
        bias -= lr * grad_b
    return w


def _build_ground_training_units():
    """
    Use micro-watersheds if present; otherwise build the Hyderabad district
    decision grid from DISTRICT_BOUNDARY.shp and available municipal KMLs.
    """
    ws_path = HYD_DIR / "hyd_micro_watersheds.geojson"
    if ws_path.exists():
        ws = gpd.read_file(ws_path).to_crs("EPSG:32644")
        ws["ws_id"] = [f"WS_{i:04d}" for i in range(len(ws))]
        return ws, "micro_watersheds"

    from agent import vector_agent

    aoi_gdf, _ = vector_agent.load_admin_polygon("HYDERABAD", level="district")
    aoi_proj = aoi_gdf.to_crs("EPSG:32644")
    grid = decision_agent._build_analysis_grid(aoi_proj, target_cells=117)
    grid["ws_id"] = grid["zone_id"]
    return grid, "hyderabad_district_grid"


def train_hyderabad_flood_model():
    """
    Train & validate Flood Priority and Facility Siting MCDA weights on real
    Hyderabad municipal ground-truth datasets (`hyderabad_data/`).
    """
    flood_path = HYD_DIR / "flood_locations_hyd.kml"
    fire_path = HYD_DIR / "fire_stations_hyd.kml"
    poll_path = HYD_DIR / "pollution_monitor_locations_hyd.kml"
    nalla_path = HYD_DIR / "nallas_hyd.kml"
    drains_path = HYD_DIR / "cannels_drains_hyd.kml"
    lakes_path = HYD_DIR / "hyd_tanks_lakes.kml"
    census_path = HYD_DIR / "hyderabad_census_data.csv"

    ws, unit_mode = _build_ground_training_units()
    floods = gpd.read_file(flood_path).to_crs("EPSG:32644")
    fires = gpd.read_file(fire_path).to_crs("EPSG:32644") if fire_path.exists() else None
    polls = gpd.read_file(poll_path).to_crs("EPSG:32644") if poll_path.exists() else None

    # Ground-truth flood label per zone (1 if >=1 flood hotspot inside or within 450 m)
    flood_buf = floods.geometry.buffer(450.0).union_all()
    y = np.array([1 if g.intersects(flood_buf) else 0 for g in ws.geometry], dtype=int)

    # Discover Hyderabad EO rasters
    all_files = decision_agent._discover_disk_artifacts("HYDERABAD_METRO", []) + decision_agent._discover_disk_artifacts("HYDERABAD", [])
    dem_tif = decision_agent._find_matching_file(all_files, ("dem_", "srtm"), (".tif", ".tiff"))
    rain_tif = decision_agent._find_matching_file(all_files, ("rainfall_", "chirps"), (".tif", ".tiff"))
    lulc_tif = decision_agent._find_matching_file(all_files, ("lulc_", "_dw"), (".tif", ".tiff"))
    sar_tif = decision_agent._find_matching_file(all_files, ("sar_flood",), (".tif", ".tiff"))

    elev = decision_agent._sample_raster_per_zone(ws, dem_tif, mode="mean")
    slope = decision_agent._sample_raster_per_zone(ws, dem_tif, mode="slope_proxy_deg")
    rain = decision_agent._sample_raster_per_zone(ws, rain_tif, mode="mean")
    water_pct = decision_agent._sample_raster_per_zone(ws, lulc_tif, mode="water_pct")
    built_pct = decision_agent._sample_raster_per_zone(ws, lulc_tif, mode="built_pct")
    forest_pct = decision_agent._sample_raster_per_zone(ws, lulc_tif, mode="forest_pct")
    sar_vv = decision_agent._sample_raster_per_zone(ws, sar_tif, mode="mean")

    # Optional hydrologic layers if present
    has_hydro = nalla_path.exists() and drains_path.exists() and lakes_path.exists()
    if has_hydro:
        nallas = gpd.read_file(nalla_path).to_crs("EPSG:32644")
        drains = gpd.read_file(drains_path).to_crs("EPSG:32644")
        lakes = gpd.read_file(lakes_path).to_crs("EPSG:32644")
        nalla_union = nallas.geometry.union_all()
        drain_union = drains.geometry.union_all()
        lake_union = lakes.geometry.union_all()
        dist_nalla = [float(g.centroid.distance(nalla_union)) for g in ws.geometry]
        dist_drain = [float(g.centroid.distance(drain_union)) for g in ws.geometry]
        dist_lake = [float(g.centroid.distance(lake_union)) for g in ws.geometry]
    else:
        dist_nalla = dist_drain = dist_lake = None

    flood_union = floods.geometry.union_all()
    dist_flood = [float(g.centroid.distance(flood_union)) for g in ws.geometry]
    dist_fire = [float(g.centroid.distance(fires.geometry.union_all())) for g in ws.geometry] if fires is not None else [2000.0] * len(ws)
    dist_poll = [float(g.centroid.distance(polls.geometry.union_all())) for g in ws.geometry] if polls is not None else [3000.0] * len(ws)

    f_low_elev = decision_agent._norm_series(elev, invert=True, default=0.5)
    f_rain = decision_agent._norm_series(rain, invert=False, default=0.5)
    combined_water = []
    for i in range(len(ws)):
        w_opt = water_pct[i] or 0.0
        vv = sar_vv[i]
        sar_s = max(0.0, min(100.0, (-10.0 - vv) * 8.0)) if vv is not None else w_opt
        if has_hydro:
            prox_bonus = 100.0 * np.exp(-min(dist_nalla[i], dist_lake[i]) / 400.0)
        else:
            prox_bonus = 100.0 * np.exp(-dist_flood[i] / 900.0)
        combined_water.append(0.4 * w_opt + 0.3 * sar_s + 0.3 * prox_bonus)
    f_water = decision_agent._norm_series(combined_water, invert=False, default=0.4)

    if has_hydro:
        drain_prox = [float(np.exp(-d / 250.0)) for d in dist_drain]
        built_raw = [0.6 * ((built_pct[i] or 50.0) / 100.0) + 0.4 * drain_prox[i] for i in range(len(ws))]
    else:
        poll_prox = [float(np.exp(-d / 2500.0)) for d in dist_poll]
        built_raw = [0.7 * ((built_pct[i] or 50.0) / 100.0) + 0.3 * poll_prox[i] for i in range(len(ws))]
    f_built = decision_agent._norm_series(built_raw, invert=False, default=0.5)

    feat_names = ["low_elevation_risk", "rainfall_intensity", "water_proximity_or_share", "built_exposure"]
    X = np.column_stack([f_low_elev, f_rain, f_water, f_built])

    # Baseline heuristic weights
    base_cfg_w = decision_agent.ARCHETYPE_CONFIGS["flood_priority"]["weights"]
    w_base = np.array([base_cfg_w[k] for k in feat_names], dtype=float)
    s_base = X @ w_base

    # 5-fold stratified-by-index cross-validation
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k_folds = 5
    cv_scores = np.zeros(len(y), dtype=float)
    fold_weights = []

    for f in range(k_folds):
        val_p = pos_idx[f::k_folds]
        val_n = neg_idx[f::k_folds]
        val_mask = np.zeros(len(y), dtype=bool)
        val_mask[np.concatenate([val_p, val_n])] = True
        w_f = _fit_nonneg_logistic_weights(X[~val_mask], y[~val_mask], l2=0.8)
        cv_scores[val_mask] = X[val_mask] @ w_f
        fold_weights.append(w_f)

    # Fit final calibrated weights on full Hyderabad ground-truth set
    w_cal = _fit_nonneg_logistic_weights(X, y, l2=0.8)
    cal_dict = {k: round(float(v), 4) for k, v in zip(feat_names, w_cal)}
    # Ensure exact sum = 1.0000
    diff = round(1.0 - sum(cal_dict.values()), 4)
    cal_dict[feat_names[0]] = round(cal_dict[feat_names[0]] + diff, 4)

    metrics = {
        "baseline_heuristic": {
            "weights": base_cfg_w,
            "roc_auc": _roc_auc(y, s_base),
            "top10_hit_rate_pct": _top_k_hit_rate(y, s_base, 0.10),
            "top20_hit_rate_pct": _top_k_hit_rate(y, s_base, 0.20),
        },
        "hyderabad_calibrated_5fold_cv": {
            "weights": cal_dict,
            "roc_auc": _roc_auc(y, cv_scores),
            "top10_hit_rate_pct": _top_k_hit_rate(y, cv_scores, 0.10),
            "top20_hit_rate_pct": _top_k_hit_rate(y, cv_scores, 0.20),
        },
    }

    # Calibrate Facility Siting weights against fire-station coverage gaps & built demand
    fac_names = ["underserved_poi_gap", "building_demand", "terrain_flatness", "land_suitability"]
    X_fac = np.column_stack([
        decision_agent._norm_series(dist_fire, invert=False, default=0.5),
        decision_agent._norm_series(built_pct, invert=False, default=0.5),
        decision_agent._norm_series(slope, invert=True, default=0.6),
        decision_agent._norm_series(
            [(0.0 if water_pct[i] is None else water_pct[i]) + (0.0 if forest_pct[i] is None else forest_pct[i] * 0.6) for i in range(len(ws))],
            invert=True,
            default=0.6,
        ),
    ])
    # Ground-truth underserved zones: far from existing fire stations (>70th percentile) & high built-up
    fire_arr = np.asarray(dist_fire, dtype=float)
    y_fac = ((fire_arr >= np.percentile(fire_arr, 70)) & (X_fac[:, 1] >= 0.4)).astype(int)
    w_fac = _fit_nonneg_logistic_weights(X_fac, y_fac, l2=0.8) if y_fac.sum() >= 3 else np.array([0.40, 0.30, 0.15, 0.15])
    fac_dict = {k: round(float(v), 4) for k, v in zip(fac_names, w_fac)}
    fac_diff = round(1.0 - sum(fac_dict.values()), 4)
    fac_dict[fac_names[0]] = round(fac_dict[fac_names[0]] + fac_diff, 4)

    census_wards = int(len(pd.read_csv(census_path))) if census_path.exists() else 0

    # Save calibrated weights for automatic use by decision_agent.py
    payload = {
        "trained_on": (
            f"hyderabad_data ({unit_mode}: {len(ws)} zones, {len(floods)} flood locations, "
            f"{len(fires) if fires is not None else 0} fire stations, "
            f"{len(polls) if polls is not None else 0} pollution monitors, {census_wards} census wards)"
        ),
        "flood_priority": cal_dict,
        "facility_siting": fac_dict,
        "metrics": metrics,
    }
    CALIBRATED_WEIGHTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot Baseline vs Calibrated comparison chart
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor="white")
    labels_m = ["ROC-AUC (x100)", "Top-10% Hit Rate (%)", "Top-20% Hit Rate (%)"]
    b_vals = [
        metrics["baseline_heuristic"]["roc_auc"] * 100.0,
        metrics["baseline_heuristic"]["top10_hit_rate_pct"],
        metrics["baseline_heuristic"]["top20_hit_rate_pct"],
    ]
    c_vals = [
        metrics["hyderabad_calibrated_5fold_cv"]["roc_auc"] * 100.0,
        metrics["hyderabad_calibrated_5fold_cv"]["top10_hit_rate_pct"],
        metrics["hyderabad_calibrated_5fold_cv"]["top20_hit_rate_pct"],
    ]
    x = np.arange(len(labels_m))
    w_bar = 0.34
    ax.bar(x - w_bar / 2, b_vals, w_bar, label="Heuristic Weights (Baseline)", color="#94A3B8")
    ax.bar(x + w_bar / 2, c_vals, w_bar, label="Hyderabad-Calibrated (5-Fold CV)", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_m)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score / Hit Rate (%)")
    ax.set_title("Decision Intelligence Calibration on Real Hyderabad Municipal Flood Data", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=2)
    fig.tight_layout()
    out_png = DECISION_DIR / "HYDERABAD_CALIBRATION_REPORT.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    rep = {
        "module": "Hyderabad Municipal Decision Intelligence Calibration",
        "watersheds_total": int(len(ws)),
        "flood_positive_watersheds": int(y.sum()),
        "ground_truth_flood_points": int(len(floods)),
        "eo_layers_used": [p.name for p in (dem_tif, rain_tif, lulc_tif, sar_tif) if p is not None],
        "metrics": metrics,
        "calibrated_weights_path": str(CALIBRATED_WEIGHTS_PATH),
        "chart_png": str(out_png),
    }
    (DECISION_DIR / "HYDERABAD_CALIBRATION_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
