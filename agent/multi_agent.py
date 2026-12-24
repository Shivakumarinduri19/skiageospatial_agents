from pathlib import Path
from datetime import datetime
import hashlib
import platform
import sys
import time

from agent import (
    critic_agent,
    geospatial_agent,
    memory_agent,
    planning_agent,
    report_agent,
    scientific_integrity_engine,
    visual_reasoning_agent,
)


# ==========================================
# 8-AGENT CLOSED-LOOP AGENTIC ORCHESTRATOR
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
MULTI_AGENT_DIR = OUTPUT_DIR / "MULTI_AGENT"
MULTI_AGENT_DIR.mkdir(parents=True, exist_ok=True)


def _sha256_file(path_obj, max_mb=50):
    try:
        if not path_obj.exists() or path_obj.stat().st_size > max_mb * 1024 * 1024:
            return None
        h = hashlib.sha256()
        with open(path_obj, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _build_provenance(plan, context, critic_result, total_duration, aoi_source):
    """Build a paper-ready reproducibility & scientific provenance manifest."""
    stats = context.get("stats", {})
    collections = []
    crs_set = set()
    scales_m = {}

    if stats.get("gee_download"):
        g = stats["gee_download"]
        collections.append(f"{g.get('sensor')} ({g.get('date_range')})")
        if g.get("scale_meters") is not None:
            scales_m["gee_optical"] = g["scale_meters"]
    if stats.get("lulc"):
        lu = stats["lulc"]
        collections.append(lu.get("model") or "GOOGLE/DYNAMICWORLD/V1")
        if lu.get("crs"):
            crs_set.add(str(lu["crs"]))
        if lu.get("scale_meters") is not None:
            scales_m["lulc"] = lu["scale_meters"]
    if stats.get("alphaearth_change"):
        aec = stats["alphaearth_change"]
        collections.append(aec.get("model", "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"))
        if aec.get("crs"):
            crs_set.add(str(aec["crs"]))
        if aec.get("scale_meters") is not None:
            scales_m["alphaearth_change"] = aec["scale_meters"]
    if stats.get("alphaearth_clustering"):
        aecl = stats["alphaearth_clustering"]
        collections.append(aecl.get("model", "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"))
        if aecl.get("crs"):
            crs_set.add(str(aecl["crs"]))
        if aecl.get("scale_meters") is not None:
            scales_m["alphaearth_clustering"] = aecl["scale_meters"]
    if stats.get("open_buildings"):
        ob = stats["open_buildings"]
        collections.append(ob.get("model", "GOOGLE/Research/open-buildings-temporal/v1"))
        if ob.get("crs"):
            crs_set.add(str(ob["crs"]))
        if ob.get("scale_meters") is not None:
            scales_m["open_buildings"] = ob["scale_meters"]
    if stats.get("terrain_dem"):
        collections.append("USGS/SRTMGL1_003")
    if stats.get("rainfall"):
        collections.append("UCSB-CHG/CHIRPS/DAILY")
    if stats.get("temperature"):
        collections.append("ECMWF/ERA5_LAND/DAILY_AGGR")
    if stats.get("network_analysis"):
        collections.append(f"OSM/{stats['network_analysis'].get('engine', 'OSRM')}")
    if stats.get("pois"):
        collections.append(f"OSM/POIs/{stats['pois'].get('engine', 'OSMnx')}")
    if stats.get("index_change"):
        ic = stats["index_change"]
        collections.append(ic.get("collection", "COPERNICUS/S2_SR_HARMONIZED"))
        if ic.get("crs"):
            crs_set.add(str(ic["crs"]))
        if ic.get("scale_meters") is not None:
            scales_m["index_change"] = ic["scale_meters"]
    if stats.get("sar_flood"):
        collections.append("COPERNICUS/S1_GRD")
    if stats.get("fastsam_digitize"):
        fs = stats["fastsam_digitize"]
        collections.append(f"FastSAM-s ({fs.get('device', 'cpu')})")
    if stats.get("vector_aoi", {}).get("vector_crs"):
        crs_set.add(str(stats["vector_aoi"]["vector_crs"]))

    checksums = {}
    for raw_path in dict.fromkeys(context.get("files", [])):
        p = Path(raw_path)
        if p.suffix.lower() in (".tif", ".tiff", ".csv", ".geojson", ".gpkg", ".json"):
            digest = _sha256_file(p)
            if digest:
                checksums[p.name] = digest

    return {
        "framework": "GeoSpatial 8-Agent Foundation-Model AI Framework",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "models": {
            "planner": planning_agent.PLANNER_MODEL,
            "vision": visual_reasoning_agent.VISION_MODEL,
        },
        "aoi_name": context.get("aoi_name"),
        "aoi_source": aoi_source,
        "data_source": plan.get("data_source"),
        "datasets_and_collections": list(dict.fromkeys(collections)),
        "crs_list": sorted(crs_set),
        "scales_meters": scales_m,
        "critic_verdict": critic_result["verdict"] if critic_result else "SKIPPED",
        "critic_confidence": critic_result["confidence"] if critic_result else None,
        "total_duration_s": total_duration,
        "artifact_checksums_sha256": checksums,
    }


def run_multi_agent(
    user_goal,
    plan=None,
    use_llm_rationale=True,
    progress_callback=None,
    max_retries=1,
    aoi_gdf=None,
    aoi_name=None,
    aoi_source="auto",
):
    """
    Execute the complete 8-Agent Closed-Loop Geospatial AI Framework:
      1. Memory Agent          -> recalls previous run for the AOI
      2. Planning Agent        -> builds & validates structured plan
      3. Geospatial Agent      -> runs raster/vector/GEE/LULC/OSM/indices tools
      4. Climate & Terrain     -> SRTM DEM, CHIRPS rainfall, ERA5-Land temperature
      5. Foundation Model      -> AlphaEarth 64-dim embeddings & Open Buildings Temporal
      6. Critic & Verifier     -> programmatic QA checks + self-correction retry signal
      7. Visual Reasoning      -> inspects rendered map PNGs via local vision LLM
      8. Report Synthesis      -> saves JSON + Markdown + printable HTML Executive Report
    """
    run_t0 = time.perf_counter()

    # Stage 1: Planning Agent
    if plan is None:
        plan = planning_agent.create_plan(user_goal, use_llm_rationale=use_llm_rationale)
    else:
        planning_agent.validate_plan(plan)

    resolved_aoi_name = aoi_name or (plan["aoi"]["name"] if plan.get("aoi") else None)

    # Stage 2: Memory Agent recall
    previous_run = memory_agent.recall_previous(resolved_aoi_name)
    trace = [
        {
            "step": 0,
            "agent": "memory_agent",
            "tool": "recall_previous",
            "status": "SUCCESS",
            "duration_s": 0.0,
            "summary": (
                f"Recalled previous run #{previous_run['id']} for {resolved_aoi_name} ({previous_run['timestamp']})."
                if previous_run else f"No previous run stored for {resolved_aoi_name or 'this task'}."
            ),
            "artifacts": [],
        },
        {
            "step": 1,
            "agent": "planning_agent",
            "tool": "create_plan",
            "status": "SUCCESS",
            "duration_s": 0.0,
            "summary": (
                f"Created {len(plan['steps'])}-step plan using `{plan['data_source']}`."
            ),
            "artifacts": [],
        },
    ]

    context = {
        "aoi_gdf": aoi_gdf,
        "aoi_name": resolved_aoi_name,
        "gee_raster": None,
        "images": [],
        "stats": {},
        "files": [],
    }

    visual_result = None
    critic_result = None
    final_status = "SUCCESS"
    error_message = None

    geo_steps = [s for s in plan["steps"] if s["agent"] == "geospatial_agent"]
    vis_steps = [s for s in plan["steps"] if s["agent"] == "visual_reasoning_agent"]

    # Stage 3: Execute Geospatial + Climate/Terrain/GFM steps
    # Run independent cloud/API evidence steps concurrently before decision synthesis
    PARALLEL_ELIGIBLE = {
        "compute_lulc", "srtm_dem", "chirps_rainfall", "era5_temperature",
        "sar_flood", "alphaearth_change", "alphaearth_clustering", "open_buildings", "find_pois",
    }
    parallel_batch = [s for s in geo_steps if s["tool"] in PARALLEL_ELIGIBLE]
    pre_steps = [s for s in geo_steps if s["tool"] not in PARALLEL_ELIGIBLE and s["tool"] != "decision_intelligence"]
    post_steps = [s for s in geo_steps if s["tool"] == "decision_intelligence"]

    def _run_seq(step_list):
        nonlocal final_status, error_message
        for step in step_list:
            if final_status != "SUCCESS":
                break
            if progress_callback:
                progress_callback(step, None)
            try:
                entry = geospatial_agent.execute_step(step, context)
                entry["step"] = len(trace)
                trace.append(entry)
                if progress_callback:
                    progress_callback(step, entry)
            except Exception as err:
                final_status = "FAILED"
                error_message = f"Step ({step['tool']}) failed: {err}"
                fail_entry = {
                    "step": len(trace),
                    "agent": step["agent"],
                    "tool": step["tool"],
                    "status": "FAILED",
                    "duration_s": 0.0,
                    "summary": str(err),
                    "artifacts": [],
                }
                trace.append(fail_entry)
                if progress_callback:
                    progress_callback(step, fail_entry)
                break

    _run_seq(pre_steps)

    if final_status == "SUCCESS" and len(parallel_batch) >= 2:
        from concurrent.futures import ThreadPoolExecutor
        import threading
        ctx_lock = threading.Lock()

        def _run_par(step):
            local_ctx = {
                "aoi_gdf": context.get("aoi_gdf"),
                "aoi_name": context.get("aoi_name"),
                "gee_raster": context.get("gee_raster"),
                "images": [],
                "stats": {},
                "files": [],
            }
            entry = geospatial_agent.execute_step(step, local_ctx)
            with ctx_lock:
                if context.get("aoi_gdf") is None and local_ctx.get("aoi_gdf") is not None:
                    context["aoi_gdf"] = local_ctx["aoi_gdf"]
                    context["aoi_name"] = local_ctx["aoi_name"]
                context["images"].extend(local_ctx["images"])
                context["stats"].update(local_ctx["stats"])
                context["files"].extend(local_ctx["files"])
            return step, entry

        with ThreadPoolExecutor(max_workers=min(4, len(parallel_batch))) as pool:
            futs = [pool.submit(_run_par, s) for s in parallel_batch]
            for fut in futs:
                try:
                    st_obj, entry = fut.result()
                    entry["step"] = len(trace)
                    entry["summary"] = "[PARALLEL] " + entry["summary"]
                    trace.append(entry)
                    if progress_callback:
                        progress_callback(st_obj, entry)
                except Exception as err:
                    final_status = "FAILED"
                    error_message = f"Parallel evidence step failed: {err}"
                    trace.append({
                        "step": len(trace),
                        "agent": "geospatial_agent",
                        "tool": "parallel_evidence",
                        "status": "FAILED",
                        "duration_s": 0.0,
                        "summary": str(err),
                        "artifacts": [],
                    })
                    break
    elif final_status == "SUCCESS":
        _run_seq(parallel_batch)

    if final_status == "SUCCESS":
        _run_seq(post_steps)

    # Stage 4: Critic & Verification Agent + Bounded Self-Correction Loop
    if final_status == "SUCCESS":
        critic_result = critic_agent.run_critic_verification(context["stats"], context)
        critic_entry = {
            "step": len(trace),
            "agent": "critic_agent",
            "tool": "critic_verification",
            "status": critic_result["verdict"],
            "duration_s": critic_result["duration_s"],
            "summary": critic_result["summary"],
            "artifacts": [],
        }
        trace.append(critic_entry)

        # Self-correction retry loop (switch_to_gee, Water=0 safe re-export, Cluster 0 safe re-export)
        retry_tool_map = {
            "switch_to_gee": "download_gee_imagery",
            "reexport_lulc_water_safe": "compute_lulc",
            "reexport_ae_cluster_zero_safe": "alphaearth_clustering",
        }
        retries_done = 0
        for suggestion in critic_result.get("retry_suggestions", []):
            if retries_done >= max_retries or suggestion not in retry_tool_map:
                continue
            retries_done += 1
            retry_tool = retry_tool_map[suggestion]
            try:
                retry_step = {
                    "step": len(trace),
                    "agent": "geospatial_agent",
                    "tool": retry_tool,
                    "params": {"aoi_name": context.get("aoi_name")},
                }
                retry_entry = geospatial_agent.execute_step(retry_step, context)
                retry_entry["summary"] = f"[AUTO-RETRY:{suggestion}] " + retry_entry["summary"]
                trace.append(retry_entry)
                critic_result = critic_agent.run_critic_verification(context["stats"], context)
                trace.append({
                    "step": len(trace),
                    "agent": "critic_agent",
                    "tool": "critic_reverify",
                    "status": critic_result["verdict"],
                    "duration_s": critic_result["duration_s"],
                    "summary": "[AFTER RETRY] " + critic_result["summary"],
                    "artifacts": [],
                })
            except Exception as retry_err:
                trace.append({
                    "step": len(trace),
                    "agent": "critic_agent",
                    "tool": "auto_retry_failed",
                    "status": "WARN",
                    "duration_s": 0.0,
                    "summary": f"Self-correction retry ({suggestion}) failed: {retry_err}",
                    "artifacts": [],
                })

    # Stage 5: Visual Reasoning Agent
    if final_status == "SUCCESS" and vis_steps:
        vs = vis_steps[0]
        if progress_callback:
            progress_callback(vs, None)
        vr = visual_reasoning_agent.run_visual_reasoning(
            user_goal=plan["goal"],
            images=context["images"],
            stats=context["stats"],
        )
        visual_result = vr
        v_entry = {
            "step": len(trace),
            "agent": "visual_reasoning_agent",
            "tool": "visual_reasoning",
            "status": vr["status"],
            "duration_s": vr["duration_s"],
            "summary": vr["summary"],
            "artifacts": vr.get("inspected_images", []),
        }
        trace.append(v_entry)
        if progress_callback:
            progress_callback(vs, v_entry)

    # Stage 6: Memory Agent historical comparison & save
    mem_deltas = memory_agent.compute_deltas(previous_run, context["stats"])
    total_duration = round(time.perf_counter() - run_t0, 2)
    unique_files = list(dict.fromkeys(context["files"]))
    provenance = _build_provenance(plan, context, critic_result, total_duration, aoi_source)

    # Formal Scientific Integrity Engine evaluation (GeoIntegrity core)
    band_cfg = None
    band_cfg_path = BASE_DIR / "agent" / "band_config.json"
    if band_cfg_path.exists():
        import json as _json
        try:
            band_cfg = _json.loads(band_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            band_cfg = None
    task_profile = "urban_lulc" if context["stats"].get("lulc") and not context["stats"].get("alphaearth_change") else (
        "building_detection" if context["stats"].get("open_buildings") and not context["stats"].get("alphaearth_change") else "district_change"
    )
    integrity_report = scientific_integrity_engine.evaluate_scientific_integrity(
        stats=context["stats"],
        context=context,
        provenance=provenance,
        band_mapping=band_cfg if plan.get("data_source") == "local_liss3" else None,
        task_profile=task_profile,
        sensor_hint="liss-3" if plan.get("data_source") == "local_liss3" else "sentinel-2",
    )
    trace.append({
        "step": len(trace),
        "agent": "scientific_integrity_engine",
        "tool": "evaluate_scientific_integrity",
        "status": integrity_report["decision"],
        "duration_s": round(integrity_report["duration_ms"] / 1000.0, 3),
        "summary": integrity_report["summary"],
        "artifacts": [],
    })

    report = {
        "framework": "GeoIntegrity — 8-Agent Foundation-Model AI Framework",
        "agents": [
            "Memory Agent (SQLite History & Deltas)",
            f"Planning Agent ({planning_agent.PLANNER_MODEL})",
            "Geospatial Agent (Raster / Vector / GEE / Spectral Indices / LULC / OSM)",
            "Climate & Terrain Agent (SRTM DEM / CHIRPS Rainfall / ERA5-Land)",
            "Foundation Model Agent (AlphaEarth 64-dim / Open Buildings Temporal)",
            "Critic & Verification Agent (Automated QA & Auto-Retry)",
            f"Visual Reasoning Agent ({visual_reasoning_agent.VISION_MODEL})",
            "Report Synthesis Agent (JSON / Markdown / Printable HTML)",
        ],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "goal": plan["goal"],
        "aoi_source": aoi_source,
        "status": final_status,
        "error": error_message,
        "total_duration_s": total_duration,
        "plan": plan,
        "trace": trace,
        "critic": critic_result,
        "integrity_report": integrity_report,
        "memory_deltas": mem_deltas,
        "previous_run": previous_run,
        "provenance": provenance,
        "stats": context["stats"],
        "visual_reasoning": visual_result,
        "generated_images": context["images"],
        "generated_files": unique_files,
    }

    # Stage 7: Report Synthesis Agent (writes JSON + MD + printable HTML)
    json_path, md_path, html_path = report_agent.generate_reports(report)
    run_id = memory_agent.save_run(
        goal=plan["goal"],
        aoi_name=context.get("aoi_name"),
        data_source=plan["data_source"],
        status=final_status,
        critic_verdict=critic_result["verdict"] if critic_result else "SKIPPED",
        duration_s=total_duration,
        stats=context["stats"],
        report_path=json_path,
    )
    report["run_id"] = run_id
    report["report_json"] = str(json_path)
    report["report_md"] = str(md_path)
    report["report_html"] = str(html_path)
    report["generated_files"].extend([str(html_path), str(md_path)])

    # Re-write with run_id included
    report_agent.generate_reports(report)
    return report
