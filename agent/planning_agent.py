from pathlib import Path
from datetime import datetime
import json
import re

from agent import decision_agent, gee_agent, global_aoi, index_change_agent, lulc_agent, network_agent, poi_agent, sar_agent, spectral_indices, vector_agent, workflow_executor


# ==========================================
# CONFIGURATION
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

PLANNER_MODEL = "qwen3:4b"

TOOL_REGISTRY = {
    "inspect_local_data": {
        "agent": "geospatial_agent",
        "description": "Inspect local GeoTIFF metadata, dimensions, CRS, stats, and spatial alignment.",
    },
    "quality_assessment": {
        "agent": "geospatial_agent",
        "description": "Run block-wise QA/QC on local GeoTIFFs (valid %, CRS, constant values, issues).",
    },
    "identify_bands": {
        "agent": "geospatial_agent",
        "description": "Match filenames and metadata tags to LISS-3 spectral bands.",
    },
    "preprocess_liss3": {
        "agent": "geospatial_agent",
        "description": "Stack 4 aligned LISS-3 bands and generate False Colour Composite GeoTIFF & PNG.",
    },
    "analyze_vector": {
        "agent": "geospatial_agent",
        "description": "Extract/inspect AOI vector boundary, check CRS, compute area (km2/ha), and check raster overlap.",
    },
    "download_gee_imagery": {
        "agent": "geospatial_agent",
        "description": "Download cloud-filtered 6-band Sentinel-2 SR / Landsat imagery from Google Earth Engine for AOI.",
    },
    "compute_ndvi": {
        "agent": "geospatial_agent",
        "description": "Compute NDVI raster, quicklook PNG, statistics, and vegetation class breakdown.",
    },
    "compute_spectral_indices": {
        "agent": "geospatial_agent",
        "description": "Compute one or more of the 9 spectral indices (NDVI, EVI, SAVI, NDWI, MNDWI, NDBI, NBR, MSI, NDSI).",
    },
    "compute_lulc": {
        "agent": "geospatial_agent",
        "description": "Fetch Dynamic World V1 (10m) LULC mode composite from GEE, clip to AOI, and compute class-wise area statistics.",
    },
    "network_analysis": {
        "agent": "geospatial_agent",
        "description": "Compute shortest/fastest path between uploaded point locations using OpenStreetMap (OSM) road networks.",
    },
    "srtm_dem": {
        "agent": "geospatial_agent",
        "description": "Compute SRTM 30m DEM elevation (min/mean/max) and slope via Google Earth Engine.",
    },
    "chirps_rainfall": {
        "agent": "geospatial_agent",
        "description": "Compute CHIRPS total and mean daily rainfall (mm) for an AOI via Google Earth Engine.",
    },
    "era5_temperature": {
        "agent": "geospatial_agent",
        "description": "Compute ERA5-Land 2m air temperature (mean/min/max C) for an AOI via Google Earth Engine.",
    },
    "alphaearth_change": {
        "agent": "geospatial_agent",
        "description": "Zero-label landscape change detection (2017–2025) using Google AlphaEarth Foundations 64-dim embeddings.",
    },
    "alphaearth_clustering": {
        "agent": "geospatial_agent",
        "description": "Unsupervised land-zone clustering on 64-dim AlphaEarth Foundations embeddings via GEE K-Means.",
    },
    "open_buildings": {
        "agent": "geospatial_agent",
        "description": "Estimate building footprints, heights, and urban growth (2016–2023) using Google Open Buildings Temporal V1.",
    },
    "find_pois": {
        "agent": "geospatial_agent",
        "description": "Search and map OpenStreetMap Points of Interest (hospitals, schools, pharmacies, banks, police, parks, etc.) inside an AOI.",
    },
    "compute_index_change": {
        "agent": "geospatial_agent",
        "description": "Compute lossless float32 bi-temporal spectral index change (ΔNDVI, ΔNDBI, ΔNDWI, or USGS dNBR burn severity) via GEE Sentinel-2.",
    },
    "decision_intelligence": {
        "agent": "geospatial_agent",
        "description": "Fuse multi-layer EO evidence with hard exclusions and MCDA sensitivity analysis to output ranked GeoJSON decision zones.",
    },
    "sar_flood": {
        "agent": "geospatial_agent",
        "description": "All-weather Sentinel-1 SAR (VV dB) surface water & flood inundation mapping via GEE.",
    },
    "fastsam_digitize": {
        "agent": "geospatial_agent",
        "description": "Auto-segment or prompt-segment objects in a GeoTIFF using FastSAM-s (YOLOv8-seg) and export georeferenced polygons.",
    },
    "spatial_analysis": {
        "agent": "geospatial_agent",
        "description": "All-in-one vector spatial analysis: buffer, clip, intersection, union, difference, dissolve, spatial_join, nearest, and centroid.",
    },
    "visual_reasoning": {
        "agent": "visual_reasoning_agent",
        "description": "Inspect generated map PNGs with a local vision LLM alongside quantitative statistics.",
    },
}


# ==========================================
# DETERMINISTIC CONTEXT EXTRACTION
# ==========================================

def _detect_scene_capabilities(aoi_match, requested_indices):
    """Determine whether local LISS-3 covers the AOI and has required bands."""
    local_sources = spectral_indices.get_available_band_sources(None)
    local_supported = spectral_indices.available_indices_for_bands(local_sources.keys())
    gee_configured = bool(gee_agent.load_gee_config().get("project_id", "").strip())

    overlaps_local = False
    if aoi_match is not None and aoi_match.get("match_type") == "global_search":
        # Global AOIs always route to GEE (never overlap local LISS-3 scene)
        overlaps_local = False
    elif aoi_match is not None and "RED" in local_sources:
        try:
            aoi_gdf, _ = vector_agent.load_admin_polygon(
                aoi_match["name"], level=aoi_match["level"]
            )
            r_poly, r_crs, *_ = vector_agent._get_raster_bounds_polygon(local_sources["RED"][0])
            overlaps_local = bool(
                aoi_gdf.to_crs(r_crs).geometry.union_all().intersects(r_poly)
            )
        except Exception:
            overlaps_local = False
    elif aoi_match is None and local_sources:
        overlaps_local = True

    missing_local_bands = [
        idx for idx in requested_indices if idx not in local_supported
    ]

    needs_gee = (
        (aoi_match is not None and not overlaps_local)
        or (len(missing_local_bands) > 0)
    )

    return {
        "local_bands": sorted(local_sources.keys()),
        "local_supported_indices": local_supported,
        "overlaps_local": overlaps_local,
        "missing_local_bands_for": missing_local_bands,
        "gee_configured": gee_configured,
        "recommended_source": "gee_sentinel2" if (needs_gee and gee_configured) else "local_liss3",
    }


def _detect_task_flags(prompt):
    text = prompt.lower()
    wants_inspect = bool(re.search(r"\b(inspect|metadata|alignment|info)\b", text))
    wants_qa = bool(re.search(r"\b(quality|qa|qc|valid|error|check data|assess)\b", text))
    wants_bands = bool(re.search(r"\b(identify\s+band|spectral\s+band|band\s+inventory|band\s+identification)\b", text))
    wants_preprocess = bool(re.search(r"\b(preprocess|stack|false colour|false color|composite|fcc)\b", text))
    wants_vector = bool(re.search(r"\b(vector|shapefile|geojson|projection|crs|area|clip|cling|aoi|overlap)\b", text))
    wants_gee = bool(re.search(r"\b(gee|earth engine|sentinel|landsat|download)\b", text))
    wants_lulc = lulc_agent.extract_lulc_request(prompt)
    wants_dem = bool(re.search(r"\b(dem|srtm|elevation|slope|terrain|topography)\b", text))
    wants_rain = bool(re.search(r"\b(rainfall|rain|chirps|precipitation|monsoon)\b", text))
    wants_temp = bool(re.search(r"\b(temperature|temp|era5|heatwave|thermal)\b", text))
    wants_ae_change = bool(re.search(r"\b(alphaearth|embedding\s+change|foundation\s+model\s+change|change\s+detection|deforestation|urban\s+change)\b", text))
    wants_ae_cluster = bool(re.search(r"\b(cluster|clustering|k-?means|unsupervised|land\s+zones?|embedding\s+cluster)\b", text))
    wants_buildings = bool(re.search(r"\b(open\s+buildings|building\s+footprints?|built\s+footprints?|building\s+growth|building\s+height|urban\s+growth|building\s+count|buildings|footprints?)\b", text))
    poi_category = poi_agent.extract_poi_category(prompt)
    index_change_req = index_change_agent.extract_index_change_request(prompt)
    decision_archetype = decision_agent.extract_decision_request(prompt)
    wants_sar = sar_agent.extract_sar_request(prompt)
    wants_digitize = bool(
        re.search(
            r"\b(digitize|digitizing|digitise|fastsam|segment\s+objects?|auto[\s-]segment|extract\s+polygons?)\b",
            text,
        )
    )
    wants_network = bool(
        re.search(
            r"\b(shortest\s+path|route|routing|network\s+analysis|osm|road\s+network|travel\s+time|fastest\s+path|navigation|path\s+between|distance\s+between)\b",
            text,
        )
    )
    wants_visual = bool(
        re.search(r"\b(visual|vision|look at|inspect map|interpret|explain|reason|analy[sz]e|map|describe|check map|patterns?)\b", text)
    )
    # Decision Intelligence automatically triggers required multi-layer evidence tools
    if decision_archetype == "facility_siting":
        wants_lulc = True
        wants_dem = True
        wants_buildings = True
        poi_category = poi_category or "hospitals"
    elif decision_archetype == "flood_priority":
        wants_lulc = True
        wants_dem = True
        wants_rain = True
        wants_sar = True
        wants_buildings = True
    elif decision_archetype == "urban_growth_targeting":
        wants_ae_change = True
        wants_buildings = True
        wants_dem = True
        wants_lulc = True
    elif decision_archetype == "agri_drought":
        wants_lulc = True
        wants_rain = True
        wants_temp = True
        wants_ndvi_req = True
    elif decision_archetype == "forest_fire_risk":
        wants_lulc = True
        wants_dem = True
        wants_temp = True
        if index_change_req is None:
            index_change_req = ("NBR", 2021, 2025)
    if decision_archetype != "agri_drought":
        wants_ndvi_req = False

    return {
        "inspect": wants_inspect,
        "qa": wants_qa,
        "bands": wants_bands,
        "preprocess": wants_preprocess,
        "vector": wants_vector,
        "gee": wants_gee,
        "lulc": wants_lulc,
        "dem": wants_dem,
        "rain": wants_rain,
        "temp": wants_temp,
        "ae_change": wants_ae_change,
        "ae_cluster": wants_ae_cluster,
        "buildings": wants_buildings,
        "poi_category": poi_category,
        "index_change_req": index_change_req,
        "decision_archetype": decision_archetype,
        "ndvi_req": wants_ndvi_req,
        "sar": wants_sar,
        "digitize": wants_digitize,
        "network": wants_network,
        "visual": wants_visual,
    }


def _ask_llm_rationale(user_goal, plan_dict):
    """Optionally enrich plan rationale & summary using local Ollama planner model."""
    try:
        client = workflow_executor.get_ollama_client()
        resp = client.chat(
            model=PLANNER_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Geospatial Planning Agent. In 2 concise sentences, "
                        "explain why this multi-agent plan achieves the user's goal. "
                        "Do not invent tools or metadata. Return plain text only."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Goal: {user_goal}\nPlan JSON:\n{json.dumps(plan_dict, indent=2)}",
                },
            ],
            think=False,
            options={"temperature": 0.1},
        )
        text = resp["message"]["content"] or ""
        # Strip reasoning tags if the local model emits them inline
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        if "</think>" in text:
            text = text.split("</think>")[-1]
        text = text.strip().strip('"')
        return text if text else None
    except Exception:
        return None


# ==========================================
# PUBLIC PLANNER
# ==========================================

def create_plan(user_goal, use_llm_rationale=True):
    """
    Create a structured, validated Multi-Agent execution plan for:
      - Planning Agent (this module)
      - Geospatial Agent
      - Visual Reasoning Agent
    """
    goal = str(user_goal or "").strip()
    if not goal:
        raise ValueError("Please enter a geospatial task or question.")

    aoi_match = vector_agent.extract_aoi_from_prompt(goal)
    if aoi_match is None:
        global_place = global_aoi.extract_global_place_from_prompt(goal)
        if global_place:
            aoi_match = {
                "level": "global",
                "name": global_place.upper(),
                "state": "Global",
                "match_type": "global_search",
            }
    req_indices, wants_all_indices = spectral_indices.extract_indices_from_prompt(goal)
    flags = _detect_task_flags(goal)

    # Check if user explicitly asks for NDVI even if regex didn't list anything else
    if (not req_indices and "ndvi" in goal.lower()) or (flags.get("ndvi_req") and "NDVI" not in req_indices):
        req_indices = list(req_indices) + ["NDVI"]

    # Avoid redundant single-date optical download when bi-temporal index change handles its own S2 scenes
    if flags["index_change_req"] and not wants_all_indices and not flags["gee"]:
        req_indices = []

    env = _detect_scene_capabilities(aoi_match, req_indices)
    needs_optical_gee = bool(req_indices) or flags["gee"]
    only_non_optical = (flags["lulc"] or flags["dem"] or flags["rain"] or flags["temp"] or flags["ae_change"] or flags["ae_cluster"] or flags["buildings"] or flags["poi_category"] or flags["index_change_req"] or flags["decision_archetype"] or flags["sar"] or flags["digitize"]) and not needs_optical_gee
    use_gee = (not only_non_optical) and (env["recommended_source"] == "gee_sentinel2" or (flags["gee"] and env["gee_configured"]))

    steps = []

    def add_step(tool, purpose, params=None):
        info = TOOL_REGISTRY[tool]
        steps.append({
            "step": len(steps) + 1,
            "agent": info["agent"],
            "tool": tool,
            "purpose": purpose,
            "params": params or {},
        })

    # 1. Data inspection / QA / Band ID / Preprocessing if requested
    if flags["inspect"]:
        add_step("inspect_local_data", "Inspect local GeoTIFF metadata and alignment.")
    if flags["qa"] or flags["preprocess"]:
        add_step("quality_assessment", "Run QA/QC validation across local raster bands.")
    if flags["bands"] or flags["preprocess"]:
        add_step("identify_bands", "Identify spectral bands from filenames and metadata.")
    if flags["preprocess"]:
        add_step("preprocess_liss3", "Stack LISS-3 bands and generate False Colour Composite.")

    # 2. Vector AOI extraction / CRS / area / overlap
    if aoi_match is not None:
        add_step(
            "analyze_vector",
            f"Extract {aoi_match['name']} ({aoi_match['level']}) boundary, check CRS, compute area, and verify overlap.",
            params={"aoi_name": aoi_match["name"], "level": aoi_match["level"]},
        )
    elif flags["vector"]:
        add_step(
            "analyze_vector",
            "Inspect uploaded vector AOI, check CRS, calculate area, and check satellite overlap.",
            params={},
        )

    # 3. GEE satellite download if needed or requested
    if use_gee:
        if aoi_match is not None:
            reason = (
                "AOI is outside local LISS-3 scene"
                if not env["overlaps_local"]
                else f"Local imagery lacks bands for {env['missing_local_bands_for']}"
            )
            add_step(
                "download_gee_imagery",
                f"Download cloud-filtered 6-band Sentinel-2 SR composite for {aoi_match['name']} ({reason}).",
                params={
                    "aoi_name": aoi_match["name"],
                    "level": aoi_match["level"],
                    "sensor_name": "Sentinel-2 SR (10m)",
                },
            )

    # 4. Spectral indices / NDVI
    if wants_all_indices or len(req_indices) > 1 or (req_indices and req_indices != ["NDVI"]):
        add_step(
            "compute_spectral_indices",
            f"Compute spectral indices: {', '.join(req_indices)}.",
            params={
                "indices": req_indices,
                "aoi_name": aoi_match["name"] if aoi_match else None,
                "level": aoi_match["level"] if aoi_match else None,
            },
        )
    elif req_indices == ["NDVI"]:
        add_step(
            "compute_ndvi",
            f"Compute NDVI ({aoi_match['name'] if aoi_match else 'full scene'}) and vegetation class breakdown.",
            params={
                "aoi_name": aoi_match["name"] if aoi_match else None,
                "level": aoi_match["level"] if aoi_match else None,
            },
        )

    # 4b. Dynamic World LULC analysis
    if flags["lulc"]:
        add_step(
            "compute_lulc",
            f"Clip Dynamic World V1 (10m) LULC for {aoi_match['name'] if aoi_match else 'AOI'} and compute class-wise area statistics.",
            params={
                "aoi_name": aoi_match["name"] if aoi_match else None,
                "level": aoi_match["level"] if aoi_match else None,
            },
        )

    # 4c. Climate & Terrain Agent (SRTM DEM, CHIRPS Rainfall, ERA5-Land Temp)
    if flags["dem"]:
        add_step(
            "srtm_dem",
            f"Compute SRTM 30m elevation and slope statistics for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )
    if flags["rain"]:
        add_step(
            "chirps_rainfall",
            f"Compute CHIRPS total and mean daily rainfall (mm) for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )
    if flags["temp"]:
        add_step(
            "era5_temperature",
            f"Compute ERA5-Land 2m air temperature (C) summary for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )

    # 4c-2. Geospatial Foundation Models (AlphaEarth + Open Buildings)
    if flags["ae_change"]:
        add_step(
            "alphaearth_change",
            f"Detect zero-label landscape change (AlphaEarth 64-dim embeddings) for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )
    if flags["ae_cluster"]:
        add_step(
            "alphaearth_clustering",
            f"Run unsupervised K-Means land-zone clustering on AlphaEarth embeddings for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )
    if flags["buildings"]:
        add_step(
            "open_buildings",
            f"Analyze Open Buildings Temporal footprint, height & growth for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )

    # 4c-3. OpenEarthAgent-inspired zero-GPU tools (OSM POIs + Bi-Temporal Index Change)
    if flags["poi_category"]:
        add_step(
            "find_pois",
            f"Find OSM POIs (`{flags['poi_category']}`) inside {aoi_match['name'] if aoi_match else 'AOI'} and export GeoJSON/CSV/map.",
            params={
                "aoi_name": aoi_match["name"] if aoi_match else None,
                "level": aoi_match["level"] if aoi_match else None,
                "category": flags["poi_category"],
            },
        )
    if flags["index_change_req"]:
        ic_idx, ic_y1, ic_y2 = flags["index_change_req"]
        add_step(
            "compute_index_change",
            f"Compute lossless float32 {'dNBR' if ic_idx == 'NBR' else 'Δ' + ic_idx} ({ic_y1}→{ic_y2}) for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={
                "aoi_name": aoi_match["name"] if aoi_match else None,
                "level": aoi_match["level"] if aoi_match else None,
                "index_type": ic_idx,
                "year_start": ic_y1,
                "year_end": ic_y2,
            },
        )

    if flags["sar"]:
        add_step(
            "sar_flood",
            f"Run all-weather Sentinel-1 SAR flood & water mapping for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={"aoi_name": aoi_match["name"] if aoi_match else None, "level": aoi_match["level"] if aoi_match else None},
        )
    if flags["digitize"]:
        use_bm = bool(re.search(r"\b(base\s*map|esri|world\s+imagery|satellite\s+map|xyz|tile)\b", goal.lower())) or (aoi_match is not None)
        add_step(
            "fastsam_digitize",
            f"Auto-digitize objects on {'basemap imagery' if use_bm else 'GeoTIFF'} using FastSAM-s for {aoi_match['name'] if aoi_match else 'SCENE'}.",
            params={
                "aoi_name": aoi_match["name"] if aoi_match else "SCENE",
                "use_basemap": use_bm,
            },
        )

    # 4c-4. Spatial Decision Intelligence (runs after all evidence layers)
    if flags["decision_archetype"]:
        add_step(
            "decision_intelligence",
            f"Run MCDA Spatial Decision Intelligence (`{flags['decision_archetype']}`) over fused evidence layers for {aoi_match['name'] if aoi_match else 'AOI'}.",
            params={
                "aoi_name": aoi_match["name"] if aoi_match else None,
                "level": aoi_match["level"] if aoi_match else None,
                "archetype": flags["decision_archetype"],
            },
        )

    # 4d. OSM Road Network Analysis (shortest path)
    if flags["network"]:
        add_step(
            "network_analysis",
            "Find shortest path between point locations using OpenStreetMap road networks.",
            params={"network_type": "walk" if "walk" in goal.lower() else ("bike" if "bike" in goal.lower() else "drive"),
                    "optimize": "travel_time" if "fastest" in goal.lower() or "travel time" in goal.lower() else "length"},
        )

    # 5. If nothing matched yet, default to inspecting existing outputs + visual reasoning
    if not steps:
        add_step("inspect_local_data", "Inspect available local satellite GeoTIFFs.")
        add_step("quality_assessment", "Verify data quality across local bands.")

    # 6. Always append Visual Reasoning Agent when maps are produced or user asks to interpret
    produces_maps = any(
        s["tool"] in (
            "preprocess_liss3", "analyze_vector", "compute_ndvi", "compute_spectral_indices",
            "compute_lulc", "network_analysis", "srtm_dem", "chirps_rainfall", "era5_temperature",
            "alphaearth_change", "alphaearth_clustering", "open_buildings",
            "find_pois", "compute_index_change", "sar_flood", "decision_intelligence",
        )
        for s in steps
    )
    if produces_maps or flags["visual"]:
        add_step(
            "visual_reasoning",
            "Visually inspect generated map PNGs using local vision LLM and cross-check with quantitative statistics.",
            params={"goal": goal},
        )

    plan = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "planner_agent": "Planning Agent",
        "planner_model": PLANNER_MODEL,
        "goal": goal,
        "aoi": {
            "name": aoi_match["name"],
            "level": aoi_match["level"],
            "state": aoi_match["state"],
            "match_type": aoi_match["match_type"],
        } if aoi_match else None,
        "requested_indices": req_indices,
        "data_source": "gee_dynamic_world" if (flags["lulc"] and not use_gee) else ("gee_sentinel2" if use_gee else "local_liss3"),
        "environment_check": env,
        "steps": steps,
        "warnings": [],
        "rationale": "",
    }

    if (aoi_match and not env["overlaps_local"]) and not env["gee_configured"]:
        plan["warnings"].append(
            f"{aoi_match['name']} is outside the local LISS-3 scene and GEE is not configured."
        )
    if env["missing_local_bands_for"] and not use_gee:
        plan["warnings"].append(
            f"Local LISS-3 lacks BLUE/SWIR2 bands required for: {', '.join(env['missing_local_bands_for'])}."
        )

    validate_plan(plan)

    if use_llm_rationale:
        llm_note = _ask_llm_rationale(goal, {
            "aoi": plan["aoi"],
            "data_source": plan["data_source"],
            "steps": [{"agent": s["agent"], "tool": s["tool"], "purpose": s["purpose"]} for s in steps],
        })
        plan["rationale"] = llm_note or _default_rationale(plan)
    else:
        plan["rationale"] = _default_rationale(plan)

    return plan


def _default_rationale(plan):
    tools = [s["tool"] for s in plan["steps"]]
    src = "Google Earth Engine (6-band Sentinel-2)" if plan["data_source"] == "gee_sentinel2" else "local LISS-3 imagery"
    return (
        f"Planned {len(tools)} step(s) using {src} to fulfill '{plan['goal']}', "
        "followed by visual inspection of generated maps and statistical cross-checking."
    )


def validate_plan(plan):
    if not isinstance(plan, dict) or not plan.get("steps"):
        raise ValueError("Invalid multi-agent plan: no steps defined.")
    for s in plan["steps"]:
        if s["tool"] not in TOOL_REGISTRY:
            raise ValueError(f"Unapproved tool in plan: {s['tool']}")
        expected_agent = TOOL_REGISTRY[s["tool"]]["agent"]
        if s["agent"] != expected_agent:
            raise ValueError(f"Tool '{s['tool']}' must be assigned to '{expected_agent}'.")
    return True
