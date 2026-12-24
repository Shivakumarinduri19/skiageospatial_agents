"""
GeoIntegrityBench — Controlled Scientific Fault-Injection Benchmark.

Evaluates 4 verification paradigms on identical clean + corrupted Earth Observation
workflows built from REAL workspace outputs (Adilabad & Singapore):
  1. No Validator (Unchecked Agent)
  2. Basic Rule Validator (bounds-only check, no cross-layer/provenance/resolution/propagation)
  3. Aggregate-Only Scorer (S = sum(w_i * C_i) >= 0.80 WITHOUT critical-gate override)
  4. GeoIntegrity (Proposed 8-dimension engine + critical override + DAG tracing + recovery)

Covers all 10 silent scientific error categories:
  spectral, radiometric, spatial, temporal, categorical,
  raster, statistical, semantic, resolution, provenance
"""

from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent import critic_agent, scientific_integrity_engine as sie

OUT_DIR = BASE_DIR / "outputs" / "GEOINTEGRITY"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR = BASE_DIR / "paper_orchestra" / "inputs" / "figures"


# ==========================================
# LOAD REAL WORKSPACE BASELINES (READ-ONLY)
# ==========================================

def _load_real_adilabad_bundle():
    lulc = json.loads((BASE_DIR / "outputs/LULC/LULC_ADILABAD_DW_REPORT.json").read_text(encoding="utf-8"))
    ndvi_raw = json.loads((BASE_DIR / "outputs/NDVI/CLIPPED_ADILABAD_S2_NDVI_REPORT.json").read_text(encoding="utf-8"))
    dem = json.loads((BASE_DIR / "outputs/CLIMATE_TERRAIN/DEM_ADILABAD_REPORT.json").read_text(encoding="utf-8"))
    rain = json.loads((BASE_DIR / "outputs/CLIMATE_TERRAIN/RAINFALL_ADILABAD_REPORT.json").read_text(encoding="utf-8"))
    temp = json.loads((BASE_DIR / "outputs/CLIMATE_TERRAIN/TEMP_ADILABAD_REPORT.json").read_text(encoding="utf-8"))
    aec = json.loads((BASE_DIR / "outputs/FOUNDATION_MODELS/ALPHAEARTH_CHANGE_ADILABAD_REPORT.json").read_text(encoding="utf-8"))
    aecl = json.loads((BASE_DIR / "outputs/FOUNDATION_MODELS/ALPHAEARTH_CLUSTERS_ADILABAD_REPORT.json").read_text(encoding="utf-8"))
    ob = json.loads((BASE_DIR / "outputs/FOUNDATION_MODELS/OPEN_BUILDINGS_ADILABAD_REPORT.json").read_text(encoding="utf-8"))

    # Normalize ndvi dict to match multi_agent context["stats"]["ndvi"] shape
    st_n = ndvi_raw["statistics"]
    ndvi = {
        "min": st_n["minimum"],
        "max": st_n["maximum"],
        "mean": st_n["mean"],
        "median": st_n["median"],
        "vegetated_percentage": st_n["vegetated_percentage"],
        "resolution_x": st_n["resolution_x"],
    }

    stats = {
        "vector_aoi": {
            "name": "ADILABAD",
            "area_km2": 4014.07,
            "vector_crs": "LCC_WGS84",
            "overlap_percentage": 0.0,
        },
        "gee_download": {"sensor": "Sentinel-2 SR", "date_range": "2026-09-23 to 2026-12-22", "scale_meters": 100},
        "ndvi": ndvi,
        "lulc": lulc,
        "terrain_dem": dem,
        "rainfall": rain,
        "temperature": temp,
        "alphaearth_change": aec,
        "alphaearth_clustering": aecl,
        "open_buildings": ob,
        "radiometry": {"median_dn": 0.24, "scale_factor_applied": 1.0},
    }

    files = [
        str(BASE_DIR / "outputs/LULC/LULC_ADILABAD_DW_50m.tif"),
        str(BASE_DIR / "outputs/FOUNDATION_MODELS/ALPHAEARTH_CHANGE_ADILABAD_2019_2025.tif"),
        str(BASE_DIR / "outputs/FOUNDATION_MODELS/ALPHAEARTH_CLUSTERS_ADILABAD_2025.tif"),
        str(BASE_DIR / "outputs/FOUNDATION_MODELS/OPEN_BUILDINGS_GROWTH_ADILABAD_2016_2023.tif"),
    ]
    files = [f for f in files if Path(f).exists()]

    provenance = {
        "datasets_and_collections": [
            "Sentinel-2 SR",
            "GOOGLE/DYNAMICWORLD/V1",
            "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
            "GOOGLE/Research/open-buildings-temporal/v1",
            "USGS/SRTMGL1_003",
            "UCSB-CHG/CHIRPS/DAILY",
            "ECMWF/ERA5_LAND/DAILY_AGGR",
        ],
        "crs_list": ["EPSG:32644", "LCC_WGS84"],
        "scales_meters": {"lulc": 50, "alphaearth_change": 100, "alphaearth_clustering": 50, "open_buildings": 50},
        "artifact_checksums_sha256": {"bundle_verified": "real_workspace_adilabad"},
    }
    band_mapping = {"GREEN": "BAND2.tif", "RED": "BAND3.tif", "NIR": "BAND4.tif", "SWIR1": "BAND5.tif"}
    return stats, files, provenance, band_mapping


def _write_dropped_class0_tif(src_tif, dst_tif):
    """Create a temporary corrupted GeoTIFF with class 0 replaced by 255 (nodata)."""
    with rasterio.open(src_tif) as src:
        arr = src.read(1)
        prof = src.profile.copy()
    arr_bad = np.where(arr == 0, 255, arr).astype(np.uint8)
    with rasterio.open(dst_tif, "w", **prof) as dst:
        dst.write(arr_bad, 1)


def _build_benchmark_cases(tmp_dir):
    base_stats, base_files, base_prov, base_bands = _load_real_adilabad_bundle()
    sg_lulc = json.loads((BASE_DIR / "outputs/LULC/LULC_SINGAPORE_DW_REPORT.json").read_text(encoding="utf-8"))

    # Copy real rasters into temp versions missing class 0 (never mutates originals!)
    bad_lulc_tif = Path(tmp_dir) / "LULC_CORRUPTED_NO_WATER0.tif"
    bad_ae_tif = Path(tmp_dir) / "ALPHAEARTH_CLUSTERS_CORRUPTED_NO_C0.tif"
    real_lulc_tif = BASE_DIR / "outputs/LULC/LULC_ADILABAD_DW_50m.tif"
    real_ae_tif = BASE_DIR / "outputs/FOUNDATION_MODELS/ALPHAEARTH_CLUSTERS_ADILABAD_2025.tif"
    _write_dropped_class0_tif(real_lulc_tif, bad_lulc_tif)
    _write_dropped_class0_tif(real_ae_tif, bad_ae_tif)

    cases = []

    def add_clean(cid, profile="district_change", tweak_fn=None):
        st, fl, pr, bm = deepcopy(base_stats), list(base_files), deepcopy(base_prov), deepcopy(base_bands)
        if tweak_fn:
            tweak_fn(st, fl, pr, bm)
        cases.append({
            "id": cid, "category": "clean", "is_faulty": False,
            "expected_fault": None, "task_profile": profile,
            "stats": st, "context": {"files": fl}, "provenance": pr,
            "band_mapping": bm, "sensor_hint": "liss-3",
        })

    def add_fault(cid, category, fault_code, mutate_fn, profile="district_change", expected_recovery=None):
        st, fl, pr, bm = deepcopy(base_stats), list(base_files), deepcopy(base_prov), deepcopy(base_bands)
        ctx = {"files": fl}
        mutate_res = mutate_fn(st, ctx, pr, bm)
        if mutate_res is False:
            pr = None
        cases.append({
            "id": cid, "category": category, "is_faulty": True,
            "expected_fault": fault_code, "task_profile": profile,
            "expected_recovery": expected_recovery,
            "stats": st, "context": ctx, "provenance": pr,
            "band_mapping": bm, "sensor_hint": "liss-3",
        })

    # --- 10 CLEAN CONTROL CASES (diverse subsets & profiles) ---
    add_clean("CLEAN_01_ADILABAD_FULL")
    add_clean("CLEAN_02_ADILABAD_REGIONAL_CLIMATE", profile="regional_climate")
    add_clean("CLEAN_03_ADILABAD_NDVI_ONLY", tweak_fn=lambda s, f, p, b: [s.pop(k, None) for k in ("alphaearth_change", "alphaearth_clustering", "open_buildings")])
    add_clean("CLEAN_04_ADILABAD_LULC_DEM", tweak_fn=lambda s, f, p, b: [s.pop(k, None) for k in ("alphaearth_change", "open_buildings", "ndvi")])
    add_clean("CLEAN_05_ADILABAD_GFM_ONLY", tweak_fn=lambda s, f, p, b: [s.pop(k, None) for k in ("ndvi", "rainfall", "temperature", "terrain_dem")])
    def _clean_bldg_10m(s, f, p, b):
        for k in ("alphaearth_change", "alphaearth_clustering", "lulc", "ndvi"):
            s.pop(k, None)
        s["open_buildings"]["scale_meters"] = 10

    def _clean_urban_lulc_30m(s, f, p, b):
        for k in ("alphaearth_change", "alphaearth_clustering", "open_buildings", "ndvi"):
            s.pop(k, None)
        s["lulc"]["scale_meters"] = 30

    add_clean("CLEAN_06_SMALL_AOI_BUILDING_10M", profile="building_detection", tweak_fn=_clean_bldg_10m)
    add_clean("CLEAN_07_URBAN_LULC_30M", profile="urban_lulc", tweak_fn=_clean_urban_lulc_30m)
    add_clean("CLEAN_08_SENTINEL2_6BAND_CLEAN", tweak_fn=lambda s, f, p, b: b.update({"BLUE": "B2", "GREEN": "B3", "RED": "B4", "NIR": "B8", "SWIR1": "B11", "SWIR2": "B12"}))
    add_clean("CLEAN_09_SLIGHT_SEASONAL_DIFF", tweak_fn=lambda s, f, p, b: s["ndvi"].update({"vegetated_percentage": 80.0, "mean": 0.42}))
    add_clean("CLEAN_10_DISTRICT_VEG_100M", profile="district_vegetation", tweak_fn=lambda s, f, p, b: s["lulc"].update({"scale_meters": 100}))

    # --- 16 FAULT-INJECTED CASES ACROSS ALL 10 CATEGORIES ---
    # 1. Spectral (2)
    add_fault("FAULT_01_BAND_SWAP_LISS3", "spectral", "spectral_band_swap",
              lambda s, c, p, b: b.update({"GREEN": "BAND5.tif", "RED": "BAND2.tif", "NIR": "BAND3.tif", "SWIR1": "BAND4.tif"}),
              expected_recovery="restore_sensor_calibration_and_recompute")
    add_fault("FAULT_02_NDVI_OUT_OF_BOUNDS", "spectral", "spectral_bounds_violation",
              lambda s, c, p, b: s["ndvi"].update({"min": -1.45, "max": 1.82}))

    # 2. Radiometric (2)
    add_fault("FAULT_03_UNSCALED_DN", "radiometric", "radiometric_scale_error",
              lambda s, c, p, b: s["radiometry"].update({"median_dn": 1850.0, "scale_factor_applied": 1.0}),
              expected_recovery="restore_sensor_calibration_and_recompute")
    add_fault("FAULT_04_DOUBLE_SCALED", "radiometric", "radiometric_scale_error",
              lambda s, c, p, b: s["radiometry"].update({"median_dn": 0.18, "scale_factor_applied": 0.0001}),
              expected_recovery="restore_sensor_calibration_and_recompute")

    # 3. Spatial (2)
    add_fault("FAULT_05_MISSING_CRS", "spatial", "spatial_crs_error",
              lambda s, c, p, b: s["vector_aoi"].update({"vector_crs": None}),
              expected_recovery="reproject_to_utm_and_recompute")
    add_fault("FAULT_06_ZERO_OVERLAP_LOCAL", "spatial", "spatial_zero_overlap",
              lambda s, c, p, b: [s.pop("gee_download", None), s.pop("lulc", None), s.pop("alphaearth_change", None)],
              expected_recovery="switch_to_gee_global")

    # 4. Temporal (2)
    add_fault("FAULT_07_REVERSED_DATES", "temporal", "temporal_date_mismatch",
              lambda s, c, p, b: s["rainfall"].update({"date_range": {"start": "2026-12-23", "end": "2026-09-24"}}))
    add_fault("FAULT_08_CROSS_YEAR_GAP", "temporal", "temporal_date_mismatch",
              lambda s, c, p, b: s["rainfall"].update({"date_range": {"start": "2024-01-01", "end": "2024-04-01"}}))

    # 5. Categorical (2) — REAL GeoTIFF class-0 drop bug!
    add_fault("FAULT_09_DW_WATER0_DROPPED", "categorical", "categorical_class0_drop",
              lambda s, c, p, b: c["files"].__setitem__(0, str(bad_lulc_tif)),
              expected_recovery="shift_plus1_reexport")
    add_fault("FAULT_10_AE_CLUSTER0_DROPPED", "categorical", "categorical_class0_drop",
              lambda s, c, p, b: c["files"].__setitem__(2, str(bad_ae_tif)),
              expected_recovery="shift_plus1_reexport")

    # 6. Raster (2)
    add_fault("FAULT_11_MISSING_ARTIFACT", "raster", "raster_artifact_missing",
              lambda s, c, p, b: c["files"].append(str(Path(tmp_dir) / "DOES_NOT_EXIST.tif")))
    add_fault("FAULT_12_INVALID_NODATA", "raster", "raster_nodata_invalid",
              lambda s, c, p, b: c.update({"invalid_nodata_flag": True}))

    # 7. Statistical (1)
    add_fault("FAULT_13_LULC_PCT_SUM_BROKEN", "statistical", "statistical_pct_sum_error",
              lambda s, c, p, b: s["lulc"]["classes"][0].update({"percentage": 12.0}))

    # 8. Semantic / Cross-Layer (2) — includes REAL Singapore tropical Snow & Ice artifact!
    add_fault("FAULT_14_TROPICAL_SNOW_SINGAPORE", "semantic", "semantic_cross_layer_conflict",
              lambda s, c, p, b: [s.update({"lulc": deepcopy(sg_lulc)}), s["temperature"].update({"temp_min_c": 24.5, "temp_mean_c": 27.8}), s.pop("open_buildings", None), s.pop("ndvi", None), s["terrain_dem"].update({"slope_mean_deg": 2.0})])
    add_fault("FAULT_15_LULC_NDVI_CONTRADICTION", "semantic", "semantic_cross_layer_conflict",
              lambda s, c, p, b: s["ndvi"].update({"mean": -0.25, "vegetated_percentage": 2.0}))

    # 9. Resolution (1) — 50 m used for building detection task!
    add_fault("FAULT_16_RES_DEGRADATION_BUILDINGS", "resolution", "resolution_degradation",
              lambda s, c, p, b: [s.pop(k, None) for k in ("alphaearth_change", "alphaearth_clustering", "lulc", "ndvi")],
              profile="building_detection",
              expected_recovery="spatial_tiling_native")

    # 10. Provenance (1)
    add_fault("FAULT_17_PROVENANCE_MISSING", "provenance", "provenance_missing",
              lambda s, c, p, b: {})
    cases[-1]["provenance"] = None

    return cases


# ==========================================
# BASELINE EVALUATORS
# ==========================================

def _run_basic_rule_validator(case):
    """Baseline 2: Legacy bounds-only validator (no cross-layer, temporal, band-swap, radiometry, resolution, or provenance)."""
    res = critic_agent.run_critic_verification(case["stats"], case["context"])
    # Strip newer Tier-1 additions to simulate legacy bounds-only critic
    legacy_checks = [
        c for c in res["checks"]
        if c["check"] not in ("AlphaEarth Cluster 0 Preserved", "Open Buildings Scale Caveat", "Output Artifacts Integrity")
    ]
    flagged = any(c["status"] == "FAIL" for c in legacy_checks)
    return flagged, []


def _run_aggregate_only_scorer(case):
    """Baseline 3: Ablation — weighted score S >= 0.80 WITHOUT critical-gate override."""
    res = sie.evaluate_scientific_integrity(
        stats=case["stats"], context=case["context"], provenance=case["provenance"],
        band_mapping=case["band_mapping"], task_profile=case["task_profile"], sensor_hint=case["sensor_hint"],
    )
    flagged = res["integrity_score"] < 0.80
    return flagged, res["fault_codes"]


def _run_geointegrity(case):
    """Proposed Method: Full 8-dimension GeoIntegrity engine + critical override + DAG tracing + recovery."""
    res = sie.evaluate_scientific_integrity(
        stats=case["stats"], context=case["context"], provenance=case["provenance"],
        band_mapping=case["band_mapping"], task_profile=case["task_profile"], sensor_hint=case["sensor_hint"],
    )
    flagged = res["decision"] in ("RECOMPUTE", "REJECT")
    return flagged, res


def _compute_metrics(preds, labels, durations_ms):
    tp = sum(1 for p, y in zip(preds, labels) if p and y)
    fp = sum(1 for p, y in zip(preds, labels) if p and not y)
    fn = sum(1 for p, y in zip(preds, labels) if not p and y)
    tn = sum(1 for p, y in zip(preds, labels) if not p and not y)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "undetected_error_rate": round(fnr, 4),
        "avg_latency_ms": round(float(np.mean(durations_ms)), 2),
    }


# ==========================================
# MAIN BENCHMARK RUNNER
# ==========================================

def run_benchmark():
    with tempfile.TemporaryDirectory() as tmp:
        cases = _build_benchmark_cases(tmp)
        labels = [c["is_faulty"] for c in cases]
        n_clean = sum(1 for y in labels if not y)
        n_fault = sum(1 for y in labels if y)

        systems = {}

        # 1. No Validator
        t0 = [0.0 for _ in cases]
        systems["No Validator"] = _compute_metrics([False] * len(cases), labels, t0)

        # 2. Basic Rule Validator
        br_preds, br_times = [], []
        for c in cases:
            ts = time.perf_counter()
            fl, _ = _run_basic_rule_validator(c)
            br_times.append((time.perf_counter() - ts) * 1000.0)
            br_preds.append(fl)
        systems["Basic Rule Validator"] = _compute_metrics(br_preds, labels, br_times)

        # 3. Aggregate-Only Scorer (NO critical override ablation!)
        ag_preds, ag_times = [], []
        for c in cases:
            ts = time.perf_counter()
            fl, _ = _run_aggregate_only_scorer(c)
            ag_times.append((time.perf_counter() - ts) * 1000.0)
            ag_preds.append(fl)
        systems["Aggregate-Only (No Override)"] = _compute_metrics(ag_preds, labels, ag_times)

        # 4. Proposed GeoIntegrity Engine
        gi_preds, gi_times = [], []
        per_cat = {}
        prop_correct = 0
        prop_total = 0
        rec_correct = 0
        rec_total = 0
        case_details = []

        for c in cases:
            ts = time.perf_counter()
            fl, res = _run_geointegrity(c)
            dt = (time.perf_counter() - ts) * 1000.0
            gi_times.append(dt)
            gi_preds.append(fl)

            cat = c["category"]
            per_cat.setdefault(cat, {"total": 0, "gi_detected": 0, "basic_detected": 0, "agg_detected": 0})
            per_cat[cat]["total"] += 1
            if fl:
                per_cat[cat]["gi_detected"] += 1
            if br_preds[len(gi_preds) - 1]:
                per_cat[cat]["basic_detected"] += 1
            if ag_preds[len(gi_preds) - 1]:
                per_cat[cat]["agg_detected"] += 1

            # Verify DAG error propagation accuracy on faulty cases
            if c["is_faulty"]:
                prop_total += 1
                expected_dag = sie.trace_error_propagation([c["expected_fault"]])
                if set(expected_dag["affected_nodes"]).issubset(set(res["error_propagation"]["affected_nodes"])):
                    prop_correct += 1

                if c.get("expected_recovery"):
                    rec_total += 1
                    if res["recovery_plan"]["optimal_action"] == c["expected_recovery"]:
                        rec_correct += 1

            case_details.append({
                "id": c["id"],
                "category": cat,
                "is_faulty": c["is_faulty"],
                "expected_fault": c["expected_fault"],
                "detected": fl,
                "decision": res["decision"],
                "score": res["integrity_score"],
                "critical_override": res["critical_override_triggered"],
                "detected_faults": res["fault_codes"],
                "optimal_recovery": res["recovery_plan"]["optimal_action"],
                "affected_nodes": len(res["error_propagation"]["affected_nodes"]),
                "duration_ms": round(dt, 2),
            })

        systems["GeoIntegrity (Proposed)"] = _compute_metrics(gi_preds, labels, gi_times)

        # Resolution-aware recovery optimization sweep across task profiles
        opt_table = [
            sie.optimize_recovery_action(tp, fault_codes=[], current_scale_m=10.0, area_km2=4014.07)
            for tp in ("building_detection", "urban_lulc", "district_change", "district_vegetation", "regional_climate")
        ]

        report = {
            "benchmark": "GeoIntegrityBench v1.0",
            "total_cases": len(cases),
            "clean_cases": n_clean,
            "faulty_cases": n_fault,
            "fault_categories": sorted(k for k in per_cat if k != "clean"),
            "systems": systems,
            "propagation_trace_accuracy": round(prop_correct / max(1, prop_total), 4),
            "recovery_exact_match_rate": round(rec_correct / max(1, rec_total), 4),
            "per_category": per_cat,
            "resolution_optimizer_sweep": [
                {k: v for k, v in r.items() if k != "candidates"} for r in opt_table
            ],
            "cases": case_details,
        }

        (OUT_DIR / "GEOINTEGRITY_BENCH_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        _write_markdown(report)
        _plot_figures(report)
        return report


def _write_markdown(rep):
    lines = [
        "# GeoIntegrityBench v1.0 — Experimental Results",
        "",
        f"- **Total Cases:** `{rep['total_cases']}` (`{rep['clean_cases']}` clean, `{rep['faulty_cases']}` fault-injected across `10` categories)",
        f"- **DAG Error Propagation Trace Accuracy (Proposed):** **`{rep['propagation_trace_accuracy']*100:.1f}%`**",
        f"- **Meaning-Preserving Recovery Exact Match (Proposed):** **`{rep['recovery_exact_match_rate']*100:.1f}%`**",
        "",
        "## 1. Baseline Comparison",
        "",
        "| System | Precision | Recall | F1 | FPR | Undetected Error Rate | Avg Overhead (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rep["systems"].items():
        lines.append(
            f"| {name} | `{m['precision']:.3f}` | `{m['recall']:.3f}` | **`{m['f1']:.3f}`** | `{m['fpr']:.3f}` | `{m['undetected_error_rate']:.3f}` | `{m['avg_latency_ms']:.2f}` |"
        )

    lines.extend([
        "",
        "## 2. Per-Category Detection Breakdown",
        "",
        "| Category | Total | Basic Rule | Aggregate-Only | GeoIntegrity (Proposed) |",
        "|---|---:|---:|---:|---:|",
    ])
    for cat, d in sorted(rep["per_category"].items()):
        lines.append(f"| `{cat}` | {d['total']} | {d['basic_detected']} | {d['agg_detected']} | **{d['gi_detected']}** |")

    lines.extend([
        "",
        "## 3. Resolution-Aware Recovery Optimizer Sweep (Adilabad, `4,014 km²`)",
        "",
        "| Task Profile | Optimal Action | Scale (m) | $L_{science}$ | Cost | Objective | Constraint Met |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for r in rep["resolution_optimizer_sweep"]:
        lines.append(
            f"| `{r['task_profile']}` | `{r['optimal_action']}` | `{r.get('optimal_scale_m')}` | `{r.get('science_loss')}` | `{r.get('normalized_cost')}` | `{r.get('objective_value')}` | `{r['constraint_satisfied']}` |"
        )

    (OUT_DIR / "GEOINTEGRITY_BENCH_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_figures(rep):
    # Figure 1: Baseline comparison bar chart
    names = list(rep["systems"].keys())
    prec = [rep["systems"][n]["precision"] for n in names]
    rec = [rep["systems"][n]["recall"] for n in names]
    f1 = [rep["systems"][n]["f1"] for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor="white")
    ax.bar(x - w, prec, w, label="Precision", color="#38BDF8")
    ax.bar(x, rec, w, label="Recall", color="#F59E0B")
    ax.bar(x + w, f1, w, label="F1-Score", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10, ha="right", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"GeoIntegrityBench v1.0 ({rep['total_cases']} Cases, 10 Fault Categories)", fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()
    p1 = OUT_DIR / "geointegrity_benchmark_comparison.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)

    # Figure 2: Per-category detection rate (fault categories only)
    cats = sorted(k for k in rep["per_category"] if k != "clean")
    gi_r = [rep["per_category"][c]["gi_detected"] / max(1, rep["per_category"][c]["total"]) for c in cats]
    ag_r = [rep["per_category"][c]["agg_detected"] / max(1, rep["per_category"][c]["total"]) for c in cats]
    br_r = [rep["per_category"][c]["basic_detected"] / max(1, rep["per_category"][c]["total"]) for c in cats]

    y = np.arange(len(cats))
    h = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 6.2), facecolor="white")
    ax.barh(y - h, br_r, h, label="Basic Rule Validator", color="#94A3B8")
    ax.barh(y, ag_r, h, label="Aggregate-Only (No Override)", color="#F59E0B")
    ax.barh(y + h, gi_r, h, label="GeoIntegrity (Proposed)", color="#10B981")
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=10)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Detection Rate (Recall)")
    ax.set_title("Per-Category Silent Scientific Error Detection", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p2 = OUT_DIR / "geointegrity_per_category_detection.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)

    if PAPER_FIG_DIR.exists():
        import shutil
        shutil.copy2(p1, PAPER_FIG_DIR / p1.name)
        shutil.copy2(p2, PAPER_FIG_DIR / p2.name)


if __name__ == "__main__":
    r = run_benchmark()
    print(json.dumps({
        "cases": r["total_cases"],
        "systems": r["systems"],
        "propagation_trace_accuracy": r["propagation_trace_accuracy"],
        "recovery_exact_match_rate": r["recovery_exact_match_rate"],
        "optimizer": r["resolution_optimizer_sweep"],
    }, indent=2))
