from pathlib import Path
import asyncio
import json
import sys

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent import (
    gee_agent,
    lulc_agent,
    multi_agent,
    planning_agent,
    spectral_indices,
    vector_agent,
    visual_reasoning_agent,
)

HOST = "127.0.0.1"
PORT = 8765
QGIS_AOI_PATH = BASE_DIR / "data" / "vectors" / "qgis_active_aoi.geojson"
DRIVE_DIR = BASE_DIR / "outputs" / "DRIVE"
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
_DRIVE_PENDING = []
_QGIS_COMMANDS = []
_QGIS_STATE = {"layers": [], "crs": None, "extent_wgs84": None}


# ==========================================
# LAYER METADATA & STYLING CLASSIFIER
# ==========================================

def _infer_style(path_obj):
    name = path_obj.name.lower()
    if "shortest_path" in name:
        return "route"
    if "pois_" in name:
        return "pois"
    if "decision_zones_" in name:
        return "decision"
    if "route_points" in name:
        return "points"
    if "dnbr_" in name or "delta_ndbi" in name:
        return "index_change_burn"
    if "delta_ndvi" in name or "delta_ndwi" in name:
        return "index_change"
    if "sar_flood" in name:
        return "water"
    if "lulc" in name or "_dw" in name:
        return "lulc"
    if "alphaearth_change" in name or "ae_change" in name:
        return "alphaearth_change"
    if "alphaearth_clusters" in name or "ae_cluster" in name:
        return "alphaearth_clusters"
    if "building_footprints" in name or "footprints" in name:
        return "buildings"
    if "open_buildings" in name or "building_growth" in name:
        return "open_buildings"
    if any(k in name for k in ("ndvi", "evi", "savi", "nbr")):
        return "ndvi"
    if any(k in name for k in ("ndwi", "mndwi", "ndsi")):
        return "water"
    if any(k in name for k in ("ndbi", "msi")):
        return "builtup"
    if "false_colour" in name or "multiband" in name or name.startswith("gee_"):
        return "multiband"
    return "raster"


def _collect_qgis_layers(report):
    """Convert report generated_files into clean QGIS-loadable layer specs."""
    layers = []
    seen = set()

    for raw_path in report.get("generated_files", []):
        p = Path(raw_path)
        if not p.exists() or str(p) in seen:
            continue
        ext = p.suffix.lower()
        if ext in (".tif", ".tiff"):
            seen.add(str(p))
            layers.append({
                "name": p.stem,
                "path": str(p.resolve()),
                "type": "raster",
                "style": _infer_style(p),
            })
        elif ext in (".gpkg", ".geojson"):
            seen.add(str(p))
            stl = _infer_style(p)
            layers.append({
                "name": p.stem,
                "path": str(p.resolve()),
                "type": "vector",
                "style": stl if stl in ("route", "points", "buildings", "pois", "decision") else "aoi",
            })

    # Prefer vector AOIs/points/routes/buildings/pois on top and key thematic rasters below
    order = {
        "pois": 0,
        "points": 1,
        "route": 2,
        "decision": 3,
        "buildings": 4,
        "aoi": 5,
        "lulc": 6,
        "alphaearth_clusters": 7,
        "alphaearth_change": 8,
        "index_change_burn": 9,
        "index_change": 10,
        "open_buildings": 11,
        "ndvi": 12,
        "water": 13,
        "builtup": 14,
        "multiband": 15,
        "raster": 16,
    }
    layers.sort(key=lambda x: order.get(x["style"], 17))
    return layers


# ==========================================
# ENDPOINTS
# ==========================================

async def health(request):
    gee_cfg = gee_agent.load_gee_config()
    admin_shps = vector_agent.find_admin_shapefiles()
    return JSONResponse({
        "status": "ok",
        "service": "GeoSpatial 8-Agent Foundation-Model API",
        "agents": 8,
        "foundation_models": True,
        "planner_model": planning_agent.PLANNER_MODEL,
        "vision_model": visual_reasoning_agent.VISION_MODEL,
        "gee_configured": bool(gee_cfg.get("project_id")),
        "gee_project": gee_cfg.get("project_id") or None,
        "india_districts_loaded": bool(admin_shps.get("district")),
        "india_states_loaded": bool(admin_shps.get("state")),
    })


async def list_aois(request):
    states, districts, _ = await asyncio.to_thread(vector_agent.list_states_and_districts)
    ref_targets = vector_agent.list_raster_targets()
    overlapping = (
        await asyncio.to_thread(vector_agent.get_overlapping_admin_areas, ref_targets[0], "district")
        if ref_targets else []
    )
    return JSONResponse({
        "overlapping_local_districts": overlapping,
        "state_count": len(states),
        "district_count": len(districts),
        "sample_districts": districts[:50],
    })


async def plan_goal(request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    goal = str(body.get("goal", "")).strip()
    if not goal:
        return JSONResponse({"error": "Missing 'goal' field."}, status_code=400)

    try:
        use_llm = bool(body.get("use_llm_rationale", True))
        plan = await asyncio.to_thread(planning_agent.create_plan, goal, use_llm)
        return JSONResponse(plan)
    except Exception as err:
        return JSONResponse({"error": str(err)}, status_code=500)


def _run_with_optional_geojson(goal, aoi_geojson=None, aoi_name="QGIS_AOI", use_vision=True):
    """Run the unified 8-agent pipeline for both text goals and active QGIS GeoJSON AOIs."""
    if aoi_geojson is not None:
        QGIS_AOI_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(QGIS_AOI_PATH, "w", encoding="utf-8") as f:
            json.dump(aoi_geojson, f)

        import geopandas as gpd
        aoi_gdf = gpd.read_file(QGIS_AOI_PATH)
        if aoi_gdf.crs is None:
            aoi_gdf = aoi_gdf.set_crs("EPSG:4326")

        plan = planning_agent.create_plan(goal, use_llm_rationale=True)
        # Active layer already provides the exact polygon geometry — skip shapefile lookup
        plan["steps"] = [s for s in plan["steps"] if s["tool"] != "analyze_vector"]

        non_vis_tools = {s["tool"] for s in plan["steps"] if s["agent"] == "geospatial_agent"}
        if not non_vis_tools or non_vis_tools <= {"inspect_local_data", "quality_assessment"}:
            # Default QGIS polygon workflow: GEE Sentinel-2 (if configured) + NDVI
            default_steps = []
            if gee_agent.load_gee_config().get("project_id"):
                default_steps.append({
                    "step": 1,
                    "agent": "geospatial_agent",
                    "tool": "download_gee_imagery",
                    "purpose": f"Download cloud-filtered 6-band Sentinel-2 SR composite for {aoi_name}.",
                    "params": {"aoi_name": aoi_name, "sensor_name": "Sentinel-2 SR (10m)"},
                })
            default_steps.append({
                "step": len(default_steps) + 1,
                "agent": "geospatial_agent",
                "tool": "compute_ndvi",
                "purpose": f"Compute NDVI and vegetation statistics for {aoi_name}.",
                "params": {"aoi_name": aoi_name},
            })
            if use_vision:
                default_steps.append({
                    "step": len(default_steps) + 1,
                    "agent": "visual_reasoning_agent",
                    "tool": "visual_reasoning",
                    "purpose": "Inspect generated map PNGs with local vision LLM alongside stats.",
                    "params": {"goal": goal},
                })
            plan["steps"] = default_steps
            plan["data_source"] = "gee_sentinel2" if gee_agent.load_gee_config().get("project_id") else "local_liss3"

        if not use_vision:
            plan["steps"] = [s for s in plan["steps"] if s["tool"] != "visual_reasoning"]

        report = multi_agent.run_multi_agent(
            goal,
            plan=plan,
            aoi_gdf=aoi_gdf,
            aoi_name=aoi_name,
            aoi_source="qgis_active_layer",
        )
        if str(QGIS_AOI_PATH) not in report["generated_files"]:
            report["generated_files"].insert(0, str(QGIS_AOI_PATH))
        report["layers"] = _collect_qgis_layers(report)
        return report

    # Standard 8-agent run (India Priority #1 + global_aoi.py fallback + GFM + Climate/Terrain)
    plan = planning_agent.create_plan(goal, use_llm_rationale=True)
    if not use_vision:
        plan["steps"] = [s for s in plan["steps"] if s["tool"] != "visual_reasoning"]

    report = multi_agent.run_multi_agent(goal, plan=plan, aoi_source="text_prompt")
    report["layers"] = _collect_qgis_layers(report)
    return report


async def run_goal(request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    goal = str(body.get("goal", "")).strip()
    if not goal:
        return JSONResponse({"error": "Missing 'goal' field."}, status_code=400)

    aoi_geojson = body.get("aoi_geojson")
    aoi_name = str(body.get("aoi_name", "QGIS_AOI")).strip() or "QGIS_AOI"
    use_vision = bool(body.get("use_vision", True))

    try:
        result = await asyncio.to_thread(
            _run_with_optional_geojson, goal, aoi_geojson, aoi_name, use_vision
        )
        return JSONResponse(result)
    except Exception as err:
        return JSONResponse({"status": "FAILED", "error": str(err)}, status_code=500)


async def digitize_raster(request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    from agent.geoagent import GeoAgent

    try:
        result = await asyncio.to_thread(
            GeoAgent().digitize,
            raster_path=body.get("raster_path"),
            aoi_name=str(body.get("aoi_name", "QGIS_DIGITIZE")).strip() or "QGIS_DIGITIZE",
            use_basemap=bool(body.get("use_basemap", False)),
            basemap=str(body.get("basemap", "esri_imagery")),
            zoom=int(body.get("zoom", 17)),
            center_lat=body.get("center_lat"),
            center_lon=body.get("center_lon"),
            bbox_wgs84=body.get("bbox_wgs84"),
            bboxes=body.get("bboxes"),
            points=body.get("points"),
            labels=body.get("labels"),
            conf=float(body.get("conf", 0.35)),
            iou=float(body.get("iou", 0.90)),
            min_area_m2=float(body.get("min_area_m2", 25.0)),
        )
        return JSONResponse(result)
    except Exception as err:
        return JSONResponse({"status": "FAILED", "error": str(err)}, status_code=500)


async def run_history(request):
    from agent.geoagent import GeoAgent

    limit = int(request.query_params.get("limit", 15))
    return JSONResponse({"runs": GeoAgent().history(limit=limit)})


def _layer_spec_for_path(p: Path, name_override: str | None = None):
    ext = p.suffix.lower()
    ltype = "raster" if ext in (".tif", ".tiff") else "vector"
    stl = _infer_style(p)
    if ltype == "vector" and stl not in ("route", "points", "buildings", "pois", "decision"):
        stl = "aoi"
    return {
        "name": name_override or p.stem,
        "path": str(p.resolve()),
        "type": ltype,
        "style": stl,
    }


async def drive_list_files(request):
    """List all geospatial layers in outputs/ and hyderabad_data/ for QGIS SkyDrive."""
    out_root = BASE_DIR / "outputs"
    hyd_root = BASE_DIR / "hyderabad_data"
    exts = {".geojson", ".gpkg", ".tif", ".tiff", ".kml"}
    items = []
    for root, label_prefix in ((out_root, "outputs"), (hyd_root, "hyderabad_data")):
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            rel = p.relative_to(root)
            folder = f"{label_prefix}/{rel.parent}" if str(rel.parent) != "." else label_prefix
            spec = _layer_spec_for_path(p)
            spec["folder"] = folder.replace("\\", "/")
            spec["size_kb"] = round(p.stat().st_size / 1024.0, 1)
            spec["mtime"] = p.stat().st_mtime
            items.append(spec)
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return JSONResponse({"files": items[:150]})


async def drive_sync_upload(request):
    """Save an active QGIS vector layer GeoJSON into outputs/DRIVE/."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    gj = body.get("geojson")
    raw_name = str(body.get("name", "qgis_layer")).strip() or "qgis_layer"
    safe_n = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in raw_name).strip("_") or "qgis_layer"
    if not isinstance(gj, dict):
        return JSONResponse({"error": "Missing 'geojson' object."}, status_code=400)

    target = DRIVE_DIR / f"{safe_n}.geojson"
    target.write_text(json.dumps(gj, indent=2), encoding="utf-8")
    return JSONResponse({"status": "SYNCED", "file": _layer_spec_for_path(target, name_override=safe_n)})


async def drive_push(request):
    """Queue a layer path to be auto-loaded by QGIS SkyDrive Auto-Sync."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    raw_path = str(body.get("path", "")).strip()
    if not raw_path or not Path(raw_path).exists():
        return JSONResponse({"error": f"File not found: {raw_path}"}, status_code=404)

    spec = _layer_spec_for_path(Path(raw_path), name_override=body.get("name"))
    _DRIVE_PENDING.append(spec)
    return JSONResponse({"status": "QUEUED", "layer": spec, "pending_count": len(_DRIVE_PENDING)})


async def drive_pending(request):
    """Return and clear pending SkyDrive push layers for QGIS."""
    layers = list(_DRIVE_PENDING)
    _DRIVE_PENDING.clear()
    return JSONResponse({"layers": layers})


async def qgis_push_command(request):
    """Queue a live QGIS remote-control action (style_layer, zoom_to, toggle_layer, export_map)."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    if not body.get("action"):
        return JSONResponse({"error": "Missing 'action' field."}, status_code=400)
    _QGIS_COMMANDS.append(body)
    return JSONResponse({"status": "QUEUED", "command": body, "pending": len(_QGIS_COMMANDS)})


async def qgis_pop_commands(request):
    """Return and clear queued QGIS remote-control commands."""
    cmds = list(_QGIS_COMMANDS)
    _QGIS_COMMANDS.clear()
    return JSONResponse({"commands": cmds})


async def qgis_update_state(request):
    """Receive live QGIS canvas state (loaded layers, CRS, extent) from the plugin."""
    try:
        body = await request.json()
        _QGIS_STATE.update(body)
        return JSONResponse({"status": "OK"})
    except Exception as err:
        return JSONResponse({"error": str(err)}, status_code=400)


async def qgis_get_state(request):
    """Return the latest live QGIS canvas state."""
    return JSONResponse(_QGIS_STATE)


async def run_spatial(request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    from agent.geoagent import GeoAgent

    try:
        result = await asyncio.to_thread(
            GeoAgent().spatial,
            operation=body.get("operation", "buffer"),
            layer_a=body.get("layer_a"),
            layer_b=body.get("layer_b"),
            distance_m=float(body.get("distance_m", 500.0)),
            dissolve_by=body.get("dissolve_by"),
            dissolve_all=bool(body.get("dissolve_all", False)),
            predicate=body.get("predicate", "intersects"),
            tag=body.get("tag"),
        )
        return JSONResponse(result)
    except Exception as err:
        return JSONResponse({"status": "FAILED", "error": str(err)}, status_code=500)


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/aois", list_aois, methods=["GET"]),
    Route("/history", run_history, methods=["GET"]),
    Route("/plan", plan_goal, methods=["POST"]),
    Route("/run", run_goal, methods=["POST"]),
    Route("/digitize", digitize_raster, methods=["POST"]),
    Route("/spatial", run_spatial, methods=["POST"]),
    Route("/drive/files", drive_list_files, methods=["GET"]),
    Route("/drive/sync", drive_sync_upload, methods=["POST"]),
    Route("/drive/push", drive_push, methods=["POST"]),
    Route("/drive/pending", drive_pending, methods=["GET"]),
    Route("/qgis/command", qgis_push_command, methods=["POST"]),
    Route("/qgis/commands", qgis_pop_commands, methods=["GET"]),
    Route("/qgis/state", qgis_update_state, methods=["POST"]),
    Route("/qgis/state", qgis_get_state, methods=["GET"]),
]

middleware = [
    Middleware(CORSMiddleware, allow_origins=["http://127.0.0.1", "http://localhost"], allow_methods=["*"], allow_headers=["*"]),
]

app = Starlette(debug=False, routes=routes, middleware=middleware)


def main():
    print(f"Starting GeoSpatial Multi-Agent API for QGIS at http://{HOST}:{PORT}")
    print("Keep this window open while using the QGIS plugin.")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
