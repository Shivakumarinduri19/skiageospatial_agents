"""
GeoIntegrity: Formal Scientific Integrity Engine for Autonomous EO Agents.

Core methodological components:
  1. 8-Dimension Sensor-Aware Verification (C_1 .. C_8) with weighted score
     S = sum_i(w_i * C_i) and hard critical-gate override.
  2. Cross-Layer Scientific Consistency checks across heterogeneous EO products
     (LULC x NDVI, Open Buildings x LULC, DEM x Water, ERA5 Temp x Snow/Ice,
      AlphaEarth x LULC/Open Buildings, Rainfall x NDVI) with uncertainty tolerance.
  3. Directed Acyclic Graph (DAG) Error Propagation Tracking that maps detected
     root-cause faults to invalidated downstream outputs and minimal selective
     recomputation subgraphs.
  4. Resolution-Aware, Meaning-Preserving Recovery Optimizer:
       a* = argmin_a [ L_science(a) + lambda * Cost(a) ]  s.t.  C_i(a) >= tau_i
  5. Uncertainty-Aware 4-Way Decision Gate:
     ACCEPT | RECOMPUTE | REQUEST_EVIDENCE | REJECT
"""

from collections import deque
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import rasterio


# ==========================================
# 1. WEIGHTS, THRESHOLDS & TASK PROFILES
# ==========================================

DIMENSION_WEIGHTS = {
    "spectral": 0.16,
    "radiometric": 0.10,
    "spatial": 0.14,
    "temporal": 0.10,
    "statistical": 0.10,
    "raster_integrity": 0.14,
    "cross_layer": 0.16,
    "provenance": 0.10,
}

CRITICAL_DIMENSIONS = {"spectral", "spatial", "raster_integrity"}
CRITICAL_OVERRIDE_THRESHOLD = 0.50

# Task-specific maximum scientifically acceptable pixel scale (meters)
TASK_RESOLUTION_PROFILES = {
    "building_detection": {"max_scale_m": 10.0, "target_scale_m": 4.0, "min_score": 0.85},
    "urban_lulc": {"max_scale_m": 30.0, "target_scale_m": 10.0, "min_score": 0.80},
    "district_change": {"max_scale_m": 100.0, "target_scale_m": 10.0, "min_score": 0.75},
    "district_vegetation": {"max_scale_m": 100.0, "target_scale_m": 30.0, "min_score": 0.75},
    "regional_climate": {"max_scale_m": 1000.0, "target_scale_m": 100.0, "min_score": 0.70},
}

# Expected sensor wavelength order (strictly increasing for standard optical stacks)
SENSOR_BAND_SPECS = {
    "sentinel-2": {"BLUE": 490, "GREEN": 560, "RED": 665, "NIR": 842, "SWIR1": 1610, "SWIR2": 2190},
    "landsat": {"BLUE": 482, "GREEN": 561, "RED": 655, "NIR": 865, "SWIR1": 1609, "SWIR2": 2201},
    "liss-3": {"GREEN": 555, "RED": 650, "NIR": 815, "SWIR1": 1625},
}

# Workflow Dependency DAG for Scientific Error Propagation Tracing
WORKFLOW_DAG = {
    "band_assignment": ["spectral_index", "raster_product"],
    "radiometric_scale": ["spectral_index", "raster_product"],
    "crs_projection": ["aoi_clip", "spatial_area", "raster_product"],
    "temporal_window": ["cross_layer_reasoning", "change_detection"],
    "nodata_policy": ["raster_product", "categorical_stats"],
    "resolution_scale": ["building_stats", "lulc_map", "spectral_index", "change_detection"],
    "aoi_clip": ["raster_product", "spatial_area"],
    "raster_product": ["spectral_index", "lulc_map", "gfm_product", "categorical_stats"],
    "spectral_index": ["vegetation_stats", "cross_layer_reasoning", "visual_interpretation"],
    "lulc_map": ["categorical_stats", "cross_layer_reasoning", "visual_interpretation"],
    "gfm_product": ["change_detection", "building_stats", "cross_layer_reasoning", "visual_interpretation"],
    "spatial_area": ["categorical_stats", "building_stats", "vegetation_stats"],
    "categorical_stats": ["cross_layer_reasoning", "scientific_conclusion"],
    "vegetation_stats": ["cross_layer_reasoning", "scientific_conclusion"],
    "building_stats": ["cross_layer_reasoning", "scientific_conclusion"],
    "change_detection": ["cross_layer_reasoning", "scientific_conclusion"],
    "cross_layer_reasoning": ["visual_interpretation", "scientific_conclusion"],
    "visual_interpretation": ["scientific_conclusion"],
    "provenance_manifest": ["scientific_conclusion"],
    "scientific_conclusion": [],
}

FAULT_TO_ROOT_NODE = {
    "spectral_band_swap": "band_assignment",
    "spectral_bounds_violation": "spectral_index",
    "radiometric_scale_error": "radiometric_scale",
    "spatial_crs_error": "crs_projection",
    "spatial_zero_overlap": "aoi_clip",
    "temporal_date_mismatch": "temporal_window",
    "categorical_class0_drop": "nodata_policy",
    "raster_nodata_invalid": "nodata_policy",
    "raster_artifact_missing": "raster_product",
    "statistical_pct_sum_error": "categorical_stats",
    "semantic_cross_layer_conflict": "cross_layer_reasoning",
    "resolution_degradation": "resolution_scale",
    "provenance_missing": "provenance_manifest",
}


# ==========================================
# 2. ERROR PROPAGATION TRACING (DAG BFS)
# ==========================================

def trace_error_propagation(fault_codes):
    """
    Trace root-cause scientific faults through WORKFLOW_DAG to identify:
      - root_nodes: original faulty workflow stages
      - affected_nodes: all downstream stages invalidated (including roots)
      - recompute_order: minimal topologically ordered subgraph to recompute
      - unaffected_nodes: stages that remain scientifically valid
    """
    root_nodes = []
    for code in fault_codes:
        node = FAULT_TO_ROOT_NODE.get(code)
        if node and node not in root_nodes:
            root_nodes.append(node)

    affected = set(root_nodes)
    queue = deque(root_nodes)
    while queue:
        cur = queue.popleft()
        for nxt in WORKFLOW_DAG.get(cur, []):
            if nxt not in affected:
                affected.add(nxt)
                queue.append(nxt)

    # Topological ordering (Kahn's algorithm over the affected subgraph)
    in_deg = {n: 0 for n in affected}
    for u in affected:
        for v in WORKFLOW_DAG.get(u, []):
            if v in affected:
                in_deg[v] += 1
    topo_q = deque(sorted(n for n, d in in_deg.items() if d == 0))
    recompute_order = []
    while topo_q:
        u = topo_q.popleft()
        recompute_order.append(u)
        for v in WORKFLOW_DAG.get(u, []):
            if v in affected:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    topo_q.append(v)

    unaffected = sorted(set(WORKFLOW_DAG.keys()) - affected)
    return {
        "root_causes": list(dict.fromkeys(fault_codes)),
        "root_nodes": root_nodes,
        "affected_nodes": sorted(affected),
        "recompute_order": recompute_order,
        "unaffected_nodes": unaffected,
        "invalidated_fraction": round(len(affected) / max(1, len(WORKFLOW_DAG)), 3),
    }


# ==========================================
# 3. RESOLUTION-AWARE RECOVERY OPTIMIZER
# ==========================================

def _estimate_science_loss(action_scale_m, target_scale_m, max_scale_m):
    """
    Normalized scientific information loss L_science in [0, 1] as resolution coarsens.
    Loss rises nonlinearly once pixel size exceeds the task's scientific threshold.
    """
    if action_scale_m <= target_scale_m:
        return 0.0
    ratio = (action_scale_m - target_scale_m) / max(1.0, max_scale_m - target_scale_m)
    return float(min(1.0, round(0.15 * ratio + 0.65 * (ratio ** 2), 4)))


def optimize_recovery_action(
    task_profile="district_change",
    fault_codes=None,
    current_scale_m=10.0,
    area_km2=4000.0,
    lam=0.35,
):
    """
    Select optimal recovery action:
      a* = argmin_a [ L_science(a) + lambda * Cost(a) ]   s.t.  C_i(a) >= tau_i

    Returns ranked feasible & infeasible candidates with exact objective values.
    """
    fault_codes = list(fault_codes or [])
    prof = TASK_RESOLUTION_PROFILES.get(task_profile, TASK_RESOLUTION_PROFILES["district_change"])
    max_scale = prof["max_scale_m"]
    target_scale = prof["target_scale_m"]
    tau = prof["min_score"]

    # Deterministic fault-specific recovery overrides (zero information loss)
    if "categorical_class0_drop" in fault_codes:
        return {
            "task_profile": task_profile,
            "optimal_action": "shift_plus1_reexport",
            "objective_value": 0.035,
            "science_loss": 0.0,
            "normalized_cost": 0.10,
            "constraint_satisfied": True,
            "tau_threshold": tau,
            "rationale": "Apply +1/-1 nodata-safe shift to preserve categorical class 0 with zero information loss.",
            "candidates": [],
        }
    if "spatial_zero_overlap" in fault_codes:
        return {
            "task_profile": task_profile,
            "optimal_action": "switch_to_gee_global",
            "objective_value": 0.105,
            "science_loss": 0.0,
            "normalized_cost": 0.30,
            "constraint_satisfied": True,
            "tau_threshold": tau,
            "rationale": "Local scene has 0% overlap with AOI; switch to cloud Sentinel-2/GEE composite.",
            "candidates": [],
        }
    if "spectral_band_swap" in fault_codes or "radiometric_scale_error" in fault_codes:
        return {
            "task_profile": task_profile,
            "optimal_action": "restore_sensor_calibration_and_recompute",
            "objective_value": 0.0525,
            "science_loss": 0.0,
            "normalized_cost": 0.15,
            "constraint_satisfied": True,
            "tau_threshold": tau,
            "rationale": "Restore sensor-verified band order / reflectance ScaleFactor and recompute affected DAG subgraph.",
            "candidates": [],
        }
    if "spatial_crs_error" in fault_codes:
        return {
            "task_profile": task_profile,
            "optimal_action": "reproject_to_utm_and_recompute",
            "objective_value": 0.042,
            "science_loss": 0.0,
            "normalized_cost": 0.12,
            "constraint_satisfied": True,
            "tau_threshold": tau,
            "rationale": "Assign/reproject to AOI UTM CRS before computing area or clipping rasters.",
            "candidates": [],
        }

    # Resolution-aware optimization across candidate execution strategies
    area_factor = min(1.0, max(0.05, float(area_km2 or 100.0) / 5000.0))
    candidates_raw = [
        ("keep_native_single", current_scale_m, min(1.0, 0.95 * area_factor)),
        ("spatial_tiling_native", target_scale, min(1.0, 0.55 * area_factor + 0.18)),
        ("coarsen_2x", current_scale_m * 2.0, min(1.0, 0.45 * area_factor)),
        ("coarsen_4x", current_scale_m * 4.0, min(1.0, 0.25 * area_factor)),
        ("coarsen_to_max_valid", max_scale, min(1.0, 0.30 * area_factor)),
    ]

    evaluated = []
    for name, sc, cost in candidates_raw:
        loss = _estimate_science_loss(sc, target_scale, max_scale)
        # Constraint C_res: scale must not exceed task threshold AND quality = 1 - loss >= tau
        quality = round(1.0 - loss, 4)
        feasible = (sc <= max_scale) and (quality >= tau)
        # Reject single-request native scale if area is large enough to hit GEE memory cap
        if name == "keep_native_single" and sc <= 10.0 and area_km2 > 1500.0:
            feasible = False
        obj = round(loss + lam * cost, 4)
        evaluated.append({
            "action": name,
            "scale_m": round(sc, 1),
            "science_loss": loss,
            "normalized_cost": round(cost, 4),
            "resolution_score": quality,
            "objective": obj,
            "feasible": feasible,
        })

    feasible_list = [c for c in evaluated if c["feasible"]]
    if feasible_list:
        best = min(feasible_list, key=lambda c: c["objective"])
        return {
            "task_profile": task_profile,
            "optimal_action": best["action"],
            "optimal_scale_m": best["scale_m"],
            "objective_value": best["objective"],
            "science_loss": best["science_loss"],
            "normalized_cost": best["normalized_cost"],
            "constraint_satisfied": True,
            "tau_threshold": tau,
            "rationale": (
                f"Selected `{best['action']}` ({best['scale_m']} m) minimizing "
                f"L_science + {lam}*Cost = {best['objective']:.3f} while meeting tau >= {tau:.2f}."
            ),
            "candidates": evaluated,
        }

    # No coarsened fallback satisfies scientific threshold -> refuse silent degradation!
    return {
        "task_profile": task_profile,
        "optimal_action": "spatial_tiling_or_request_evidence",
        "optimal_scale_m": target_scale,
        "objective_value": None,
        "science_loss": None,
        "normalized_cost": None,
        "constraint_satisfied": False,
        "tau_threshold": tau,
        "rationale": (
            f"Current/coarsened scales exceed `{task_profile}` max threshold ({max_scale} m) "
            f"or violate tau >= {tau:.2f}. Refusing silent resolution degradation; tile AOI or request finer data."
        ),
        "candidates": evaluated,
    }


# ==========================================
# 4. DATE PARSING HELPER
# ==========================================

def _parse_date(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s)[:10])
    except Exception:
        return None


# ==========================================
# 5. FORMAL 8-DIMENSION VERIFICATION ENGINE
# ==========================================

def evaluate_scientific_integrity(
    stats,
    context=None,
    provenance=None,
    band_mapping=None,
    task_profile="district_change",
    sensor_hint=None,
    temporal_max_gap_days=180,
):
    """
    Evaluate all 8 formal scientific dimensions C_1..C_8, run cross-layer
    consistency checks, compute S = sum(w_i * C_i) with critical-gate override,
    trace error propagation, and compute optimal recovery action.
    """
    t0 = time.perf_counter()
    context = context or {}
    stats = stats or {}
    findings = []
    fault_codes = []

    def add_finding(dim, name, status, score_impact, detail, fault_code=None):
        findings.append({
            "dimension": dim,
            "check": name,
            "status": status,  # PASS | WARN | FAIL
            "detail": detail,
            "fault_code": fault_code,
        })
        if fault_code and fault_code not in fault_codes:
            fault_codes.append(fault_code)

    dim_scores = {d: 1.0 for d in DIMENSION_WEIGHTS}

    def penalize(dim, amount):
        dim_scores[dim] = max(0.0, round(dim_scores[dim] - amount, 4))

    # --- C1: SPECTRAL CORRECTNESS ---
    if band_mapping:
        # Check physical wavelength ordering (e.g. GREEN < RED < NIR < SWIR1 < SWIR2)
        sensor_key = (sensor_hint or "sentinel-2").lower()
        spec = SENSOR_BAND_SPECS.get(
            next((k for k in SENSOR_BAND_SPECS if k in sensor_key), "sentinel-2")
        )
        # Extract integer band numbers from filenames or ints (e.g. "BAND3.tif" -> 3)
        import re
        extracted = {}
        for bname, bref in band_mapping.items():
            bup = str(bname).upper()
            if bup in spec:
                if isinstance(bref, (int, float)):
                    extracted[bup] = int(bref)
                else:
                    m = re.search(r"(\d+)", Path(str(bref)).stem)
                    if m:
                        extracted[bup] = int(m.group(1))
        ordered_present = [b for b in ("BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2") if b in extracted]
        swapped = []
        for i in range(len(ordered_present) - 1):
            b1, b2 = ordered_present[i], ordered_present[i + 1]
            if extracted[b1] >= extracted[b2]:
                swapped.append(f"{b1}({extracted[b1]})>={b2}({extracted[b2]})")
        if swapped:
            penalize("spectral", 0.90)
            add_finding(
                "spectral",
                "Sensor Band Ordering",
                "FAIL",
                -0.90,
                f"Physically invalid band order detected: {', '.join(swapped)}.",
                "spectral_band_swap",
            )
        else:
            add_finding("spectral", "Sensor Band Ordering", "PASS", 0.0, f"Monotonic order verified: {ordered_present}.")

    ndvi = stats.get("ndvi")
    if ndvi:
        mn, mx = ndvi.get("min"), ndvi.get("max")
        if mn is not None and mx is not None and -1.001 <= mn <= mx <= 1.001:
            add_finding("spectral", "NDVI Bounds [-1, 1]", "PASS", 0.0, f"[{mn:.3f}, {mx:.3f}], mean={ndvi.get('mean')}")
        else:
            penalize("spectral", 0.85)
            add_finding("spectral", "NDVI Bounds [-1, 1]", "FAIL", -0.85, f"Out-of-bounds NDVI: [{mn}, {mx}].", "spectral_bounds_violation")

    si = stats.get("spectral_indices")
    if si:
        bad = []
        for r in si.get("summary_rows", []):
            idx = r["index"]
            lim = 1.501 if idx == "SAVI" else (5.001 if idx == "MSI" else 1.001)
            lo_lim = -0.001 if idx == "MSI" else -lim
            if not (lo_lim <= r["min"] <= r["max"] <= lim):
                bad.append(f"{idx}:[{r['min']},{r['max']}]")
        if bad:
            penalize("spectral", 0.80)
            add_finding("spectral", "Spectral Index Bounds", "FAIL", -0.80, f"Invalid bounds: {', '.join(bad)}.", "spectral_bounds_violation")
        else:
            add_finding("spectral", "Spectral Index Bounds", "PASS", 0.0, f"All {len(si.get('summary_rows', []))} index/indices valid.")

    # --- C2: RADIOMETRIC CORRECTNESS ---
    rad = stats.get("radiometry")
    if rad:
        med_dn = rad.get("median_dn")
        sf = rad.get("scale_factor_applied")
        if med_dn is not None and med_dn > 2.0 and (sf is None or sf >= 1.0):
            penalize("radiometric", 0.75)
            add_finding(
                "radiometric",
                "Reflectance Scaling",
                "FAIL",
                -0.75,
                f"Integer DN median={med_dn:.1f} (>2.0) without ScaleFactor applied.",
                "radiometric_scale_error",
            )
        elif med_dn is not None and med_dn <= 2.0 and sf is not None and sf < 0.01:
            penalize("radiometric", 0.65)
            add_finding(
                "radiometric",
                "Reflectance Scaling",
                "FAIL",
                -0.65,
                f"Possible double-scaling: median={med_dn:.4f} with ScaleFactor={sf}.",
                "radiometric_scale_error",
            )
        else:
            add_finding("radiometric", "Reflectance Scaling", "PASS", 0.0, "Reflectance/DN scaling verified.")

    # --- C3: SPATIAL CORRECTNESS ---
    va = stats.get("vector_aoi")
    if va:
        if not va.get("vector_crs"):
            penalize("spatial", 0.90)
            add_finding("spatial", "Vector CRS Defined", "FAIL", -0.90, "Missing CRS definition on AOI vector.", "spatial_crs_error")
        else:
            add_finding("spatial", "Vector CRS Defined", "PASS", 0.0, str(va["vector_crs"])[:60])

        area = va.get("area_km2") or va.get("total_area_km2")
        if area is not None and area <= 0:
            penalize("spatial", 0.60)
            add_finding("spatial", "AOI Area Positive", "FAIL", -0.60, f"Invalid non-positive area: {area}", "spatial_crs_error")

        ov = va.get("overlap_percentage")
        if ov is not None and ov == 0.0 and not stats.get("gee_download") and not stats.get("lulc") and not stats.get("alphaearth_change"):
            penalize("spatial", 0.65)
            add_finding("spatial", "Scene Overlap", "FAIL", -0.65, "0% overlap with local scene and no cloud source used.", "spatial_zero_overlap")

    # Resolution-adequacy check against task_profile
    observed_scales = []
    for k in ("lulc", "alphaearth_change", "alphaearth_clustering", "open_buildings"):
        if stats.get(k, {}).get("scale_meters") is not None:
            observed_scales.append((k, float(stats[k]["scale_meters"])))
    if stats.get("ndvi", {}).get("resolution_x") is not None:
        observed_scales.append(("ndvi", float(stats["ndvi"]["resolution_x"])))

    prof = TASK_RESOLUTION_PROFILES.get(task_profile, TASK_RESOLUTION_PROFILES["district_change"])
    res_warn_penalty = 0.0
    for layer_name, sc in observed_scales:
        if sc > prof["max_scale_m"]:
            penalize("spatial", 0.55)
            add_finding(
                "spatial",
                f"Resolution Adequacy ({layer_name})",
                "FAIL",
                -0.55,
                f"Observed scale {sc:.0f} m exceeds `{task_profile}` max threshold {prof['max_scale_m']:.0f} m.",
                "resolution_degradation",
            )
        elif sc > prof["target_scale_m"]:
            # Cap cumulative non-fatal WARN notices so valid coarse layers never trigger a critical override
            step_pen = min(0.06, max(0.0, 0.24 - res_warn_penalty))
            res_warn_penalty += step_pen
            if step_pen > 0:
                penalize("spatial", step_pen)
            add_finding(
                "spatial",
                f"Resolution Notice ({layer_name})",
                "WARN",
                -step_pen,
                f"Scale {sc:.0f} m is coarser than target {prof['target_scale_m']:.0f} m (within max {prof['max_scale_m']:.0f} m).",
            )

    # --- C4: TEMPORAL CORRECTNESS ---
    dated_layers = []
    for k in ("lulc", "rainfall", "temperature"):
        dr = stats.get(k, {}).get("date_range")
        if isinstance(dr, dict):
            d_end = _parse_date(dr.get("end"))
            d_start = _parse_date(dr.get("start"))
            if d_start and d_end and d_end < d_start:
                penalize("temporal", 0.70)
                add_finding("temporal", f"Date Order ({k})", "FAIL", -0.70, f"End date {dr['end']} < start date {dr['start']}.", "temporal_date_mismatch")
            if d_end:
                dated_layers.append((k, d_end))
    if len(dated_layers) >= 2:
        dates = [d for _, d in dated_layers]
        gap = (max(dates) - min(dates)).days
        if gap > temporal_max_gap_days:
            penalize("temporal", 0.55)
            add_finding(
                "temporal",
                "Cross-Layer Temporal Alignment",
                "FAIL",
                -0.55,
                f"Layer observation gap is {gap} days (> {temporal_max_gap_days} days): {[(k, str(d.date())) for k, d in dated_layers]}.",
                "temporal_date_mismatch",
            )
        else:
            add_finding("temporal", "Cross-Layer Temporal Alignment", "PASS", 0.0, f"Observation gap {gap} days (within {temporal_max_gap_days}-day limit).")

    # --- C5: STATISTICAL CORRECTNESS ---
    lulc = stats.get("lulc")
    if lulc:
        pct_sum = sum(float(c.get("percentage", 0.0)) for c in lulc.get("classes", []))
        if not (98.0 <= pct_sum <= 102.0):
            penalize("statistical", 0.75)
            add_finding("statistical", "LULC % Conservation", "FAIL", -0.75, f"Class percentages sum to {pct_sum:.2f}% (expected ~100%).", "statistical_pct_sum_error")
        else:
            add_finding("statistical", "LULC % Conservation", "PASS", 0.0, f"Class sum = {pct_sum:.2f}%.")

    aecl = stats.get("alphaearth_clustering")
    if aecl:
        pct_s = sum(float(r.get("percentage", 0.0)) for r in aecl.get("clusters", []))
        if not (98.0 <= pct_s <= 102.0):
            penalize("statistical", 0.75)
            add_finding("statistical", "AlphaEarth Cluster % Conservation", "FAIL", -0.75, f"Cluster percentages sum to {pct_s:.2f}%.", "statistical_pct_sum_error")
        else:
            add_finding("statistical", "AlphaEarth Cluster % Conservation", "PASS", 0.0, f"Cluster sum = {pct_s:.2f}%.")

    aec = stats.get("alphaearth_change")
    if aec:
        st_c = aec.get("statistics", {})
        if not (0.0 <= st_c.get("min", -1) <= st_c.get("max", 3) <= 2.001):
            penalize("statistical", 0.80)
            add_finding("statistical", "Cosine Distance Bounds [0, 2]", "FAIL", -0.80, f"Invalid range: [{st_c.get('min')}, {st_c.get('max')}].", "spectral_bounds_violation")

    # --- C6: RASTER INTEGRITY (Nodata + Class-0 Preservation + Artifacts) ---
    files = list(dict.fromkeys(context.get("files", [])))
    if files:
        missing = [Path(p).name for p in files if not Path(p).exists() or Path(p).stat().st_size == 0]
        if missing:
            penalize("raster_integrity", 0.75)
            add_finding("raster_integrity", "Output Artifacts Integrity", "FAIL", -0.75, f"Missing/empty: {', '.join(missing[:5])}", "raster_artifact_missing")
        else:
            add_finding("raster_integrity", "Output Artifacts Integrity", "PASS", 0.0, f"All {len(files)} artifact(s) present & non-empty.")

    # Nodata-policy explicit fault flag (for fault injection & raster headers)
    if context.get("invalid_nodata_flag"):
        penalize("raster_integrity", 0.70)
        add_finding("raster_integrity", "Raster Nodata Declaration", "FAIL", -0.70, "Raster nodata conflicts with valid data domain.", "raster_nodata_invalid")

    # Dynamic World Water=0 preservation
    if lulc:
        water_stat = next((c for c in lulc.get("classes", []) if c.get("class_id") == 0), None)
        lulc_tifs = [p for p in files if "lulc_" in Path(p).name.lower() and p.lower().endswith(".tif")]
        if water_stat and water_stat.get("percentage", 0) >= 0.5 and lulc_tifs and Path(lulc_tifs[-1]).exists():
            with rasterio.open(lulc_tifs[-1]) as src:
                arr = src.read(1)
            if bool(np.any(arr == 0)):
                add_finding("raster_integrity", "Dynamic World Class 0 (Water)", "PASS", 0.0, f"Class 0 preserved ({water_stat['percentage']:.2f}%).")
            else:
                penalize("raster_integrity", 0.85)
                add_finding("raster_integrity", "Dynamic World Class 0 (Water)", "FAIL", -0.85, "Water (class 0) reported in stats but absent in GeoTIFF!", "categorical_class0_drop")

    # AlphaEarth Cluster 0 preservation
    if aecl:
        c0_stat = next((r for r in aecl.get("clusters", []) if r.get("cluster_id") == 0), None)
        ae_tifs = [p for p in files if "alphaearth_clusters" in Path(p).name.lower() and p.lower().endswith(".tif")]
        if c0_stat and c0_stat.get("percentage", 0) >= 0.5 and ae_tifs and Path(ae_tifs[-1]).exists():
            with rasterio.open(ae_tifs[-1]) as src:
                arr = src.read(1)
            if bool(np.any(arr == 0)):
                add_finding("raster_integrity", "AlphaEarth Cluster 0 Preserved", "PASS", 0.0, f"Cluster 0 preserved ({c0_stat['percentage']:.2f}%).")
            else:
                penalize("raster_integrity", 0.85)
                add_finding("raster_integrity", "AlphaEarth Cluster 0 Preserved", "FAIL", -0.85, "Cluster 0 reported in stats but absent in GeoTIFF!", "categorical_class0_drop")

    # --- C7: CROSS-LAYER SCIENTIFIC CONSISTENCY ---
    cross_checks_run = 0

    # 7a. LULC x NDVI (Vegetation consistency)
    if lulc and ndvi:
        cross_checks_run += 1
        classes = {c["class_name"]: float(c.get("percentage", 0.0)) for c in lulc.get("classes", [])}
        veg_share = classes.get("Trees", 0.0) + classes.get("Crops", 0.0) + classes.get("Grass", 0.0) + classes.get("Shrub & Scrub", 0.0)
        ndvi_veg = ndvi.get("vegetated_percentage")
        ndvi_mean = ndvi.get("mean")
        if veg_share >= 60.0 and ndvi_mean is not None and ndvi_mean < 0.15:
            penalize("cross_layer", 0.60)
            add_finding("cross_layer", "LULC x NDVI Consistency", "FAIL", -0.60, f"High vegetated LULC ({veg_share:.1f}%) contradicts low NDVI mean ({ndvi_mean:.3f}).", "semantic_cross_layer_conflict")
        elif veg_share <= 15.0 and ndvi_mean is not None and ndvi_mean > 0.55:
            penalize("cross_layer", 0.60)
            add_finding("cross_layer", "LULC x NDVI Consistency", "FAIL", -0.60, f"Low vegetated LULC ({veg_share:.1f}%) contradicts high NDVI mean ({ndvi_mean:.3f}).", "semantic_cross_layer_conflict")
        elif veg_share >= 50.0 and ndvi_veg is not None and abs(veg_share - ndvi_veg) <= 25.0:
            add_finding("cross_layer", "LULC x NDVI Consistency", "PASS", 0.0, f"Consistent: LULC veg {veg_share:.1f}% vs NDVI>=0.2 {ndvi_veg:.1f}% (seasonality/mixed-pixel tol. 25%).")
        else:
            penalize("cross_layer", 0.10)
            add_finding("cross_layer", "LULC x NDVI Consistency", "WARN", -0.10, f"Partial divergence: LULC veg {veg_share:.1f}% vs NDVI mean={ndvi_mean}.")

    # 7b. ERA5-Land Temperature x Dynamic World Snow & Ice (catches Singapore artifact!)
    temp = stats.get("temperature")
    if lulc and temp:
        cross_checks_run += 1
        snow_pct = next((float(c.get("percentage", 0.0)) for c in lulc.get("classes", []) if c.get("class_name") == "Snow & Ice"), 0.0)
        t_min = temp.get("temp_min_c", 0.0)
        if snow_pct >= 0.2 and t_min > 5.0:
            penalize("cross_layer", 0.55)
            add_finding(
                "cross_layer",
                "ERA5 Temp x Snow/Ice Plausibility",
                "FAIL",
                -0.55,
                f"LULC reports {snow_pct:.2f}% Snow & Ice while ERA5-Land T_min={t_min:.1f} C (> 5 C) — likely cloud/glint misclassification.",
                "semantic_cross_layer_conflict",
            )
        else:
            add_finding("cross_layer", "ERA5 Temp x Snow/Ice Plausibility", "PASS", 0.0, f"Snow={snow_pct:.2f}%, T_min={t_min:.1f} C.")

    # 7c. Open Buildings x LULC Built Area (scale-aware comparison)
    ob = stats.get("open_buildings")
    if ob and lulc:
        cross_checks_run += 1
        ob_km2 = float(ob.get("stats_end", {}).get("built_footprint_km2", 0.0))
        dw_built_km2 = next((float(c.get("area_km2", 0.0)) for c in lulc.get("classes", []) if c.get("class_name") == "Built Area"), 0.0)
        if dw_built_km2 > 0 and ob_km2 > 0:
            # Built Area in DW includes roads/paved lots, so footprint <= DW Built Area * 1.5 is expected
            if ob_km2 > dw_built_km2 * 2.0:
                penalize("cross_layer", 0.45)
                add_finding("cross_layer", "Open Buildings x LULC Built", "FAIL", -0.45, f"Building footprint ({ob_km2:.1f} km2) exceeds 2x DW Built Area ({dw_built_km2:.1f} km2).", "semantic_cross_layer_conflict")
            else:
                add_finding("cross_layer", "Open Buildings x LULC Built", "PASS", 0.0, f"Plausible: Open Buildings footprint {ob_km2:.1f} km2 vs DW Built Area {dw_built_km2:.1f} km2 (includes roads/lots).")

    # 7d. SRTM DEM x Water plausibility
    dem = stats.get("terrain_dem")
    if dem and lulc:
        cross_checks_run += 1
        slope_mean = float(dem.get("slope_mean_deg", 0.0))
        water_pct = next((float(c.get("percentage", 0.0)) for c in lulc.get("classes", []) if c.get("class_name") == "Water"), 0.0)
        if water_pct > 25.0 and slope_mean > 20.0:
            penalize("cross_layer", 0.45)
            add_finding("cross_layer", "DEM Slope x Water Plausibility", "FAIL", -0.45, f"Water share {water_pct:.1f}% implausible on steep mean slope {slope_mean:.1f} deg.", "semantic_cross_layer_conflict")
        else:
            add_finding("cross_layer", "DEM Slope x Water Plausibility", "PASS", 0.0, f"Water={water_pct:.2f}%, mean slope={slope_mean:.1f} deg.")

    # 7e. AlphaEarth Change x Open Buildings Growth consistency
    if aec and ob:
        cross_checks_run += 1
        hot_km2 = float(aec.get("statistics", {}).get("hotspot_area_km2", 0.0))
        ob_delta_km2 = float(ob.get("stats_end", {}).get("built_footprint_km2", 0.0)) - float(ob.get("stats_start", {}).get("built_footprint_km2", 0.0))
        if ob_delta_km2 > 0 and hot_km2 < ob_delta_km2 * 0.25:
            penalize("cross_layer", 0.15)
            add_finding("cross_layer", "AlphaEarth x Open Buildings Growth", "WARN", -0.15, f"AlphaEarth hotspots ({hot_km2:.2f} km2) smaller than building growth ({ob_delta_km2:.2f} km2); verify date window & threshold.")
        else:
            add_finding("cross_layer", "AlphaEarth x Open Buildings Growth", "PASS", 0.0, f"Hotspots ({hot_km2:.2f} km2) plausibly encompass building footprint delta ({ob_delta_km2:+.2f} km2).")

    # 7f. Explicit semantic contradiction flag for fault-injection testing
    if stats.get("claimed_dominant_class") and lulc:
        cross_checks_run += 1
        if str(stats["claimed_dominant_class"]).lower() != str(lulc.get("dominant_class", "")).lower():
            penalize("cross_layer", 0.70)
            add_finding("cross_layer", "Semantic Land-Cover Claim", "FAIL", -0.70, f"Claimed dominant `{stats['claimed_dominant_class']}` contradicts LULC `{lulc.get('dominant_class')}`.", "semantic_cross_layer_conflict")

    if cross_checks_run == 0:
        # Neutral uncertainty penalty: insufficient heterogeneous evidence to cross-validate
        penalize("cross_layer", 0.20)
        add_finding("cross_layer", "Cross-Layer Coverage", "WARN", -0.20, "Single-product run: insufficient independent layers for cross-validation.")

    # --- C8: PROVENANCE COMPLETENESS ---
    if provenance is None:
        penalize("provenance", 0.80)
        add_finding("provenance", "Provenance Manifest", "FAIL", -0.80, "Missing reproducibility/provenance manifest.", "provenance_missing")
    else:
        required = ("datasets_and_collections", "crs_list", "scales_meters", "artifact_checksums_sha256")
        missing_keys = [k for k in required if not provenance.get(k)]
        if missing_keys:
            penalize("provenance", 0.65)
            add_finding("provenance", "Provenance Completeness", "FAIL", -0.65, f"Missing provenance fields: {missing_keys}.", "provenance_missing")
        else:
            add_finding("provenance", "Provenance Completeness", "PASS", 0.0, f"{len(provenance['datasets_and_collections'])} collection(s), {len(provenance['artifact_checksums_sha256'])} SHA-256 hash(es).")

    # ==========================================
    # AGGREGATE SCORE S = sum(w_i * C_i)
    # ==========================================
    aggregate_score = round(sum(DIMENSION_WEIGHTS[d] * dim_scores[d] for d in DIMENSION_WEIGHTS), 4)
    critical_failures = [
        d for d in CRITICAL_DIMENSIONS if dim_scores[d] < CRITICAL_OVERRIDE_THRESHOLD
    ]
    any_fail = any(f["status"] == "FAIL" for f in findings)

    # Uncertainty-Aware 4-Way Decision Gate with Critical Override
    if critical_failures:
        decision = "REJECT" if not fault_codes else "RECOMPUTE"
        override_triggered = True
    elif any_fail:
        decision = "RECOMPUTE"
        override_triggered = False
    elif cross_checks_run == 0 or aggregate_score < 0.80:
        decision = "REQUEST_EVIDENCE"
        override_triggered = False
    else:
        decision = "ACCEPT"
        override_triggered = False

    propagation = trace_error_propagation(fault_codes)
    area_val = (
        stats.get("alphaearth_change", {}).get("statistics", {}).get("total_area_km2")
        or stats.get("lulc", {}).get("total_area_km2")
        or stats.get("vector_aoi", {}).get("area_km2")
        or 4000.0
    )
    max_obs_scale = max((sc for _, sc in observed_scales), default=10.0)
    recovery = optimize_recovery_action(
        task_profile=task_profile,
        fault_codes=fault_codes,
        current_scale_m=max_obs_scale,
        area_km2=float(area_val),
    )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "engine": "GeoIntegrity Scientific Integrity Engine",
        "integrity_score": aggregate_score,
        "dimension_scores": dim_scores,
        "dimension_weights": DIMENSION_WEIGHTS,
        "critical_failures": sorted(critical_failures),
        "critical_override_triggered": override_triggered,
        "decision": decision,  # ACCEPT | RECOMPUTE | REQUEST_EVIDENCE | REJECT
        "cross_layer_checks_run": cross_checks_run,
        "fault_codes": fault_codes,
        "findings": findings,
        "error_propagation": propagation,
        "recovery_plan": recovery,
        "task_profile": task_profile,
        "duration_ms": duration_ms,
        "summary": (
            f"GeoIntegrity S={aggregate_score:.3f} | Decision={decision}"
            + (" [CRITICAL OVERRIDE]" if override_triggered else "")
            + f" | Faults={len(fault_codes)} | Cross-layer checks={cross_checks_run}"
        ),
    }
