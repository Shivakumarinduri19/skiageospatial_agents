"""
GeoAgent — Single, Simple Public Entry Point for the Entire Platform.

Usage:
    from agent import GeoAgent

    ga = GeoAgent()
    plan = ga.plan("Where should we build a new hospital in Adilabad?")
    result = ga.ask("Crop drought stress priority in Adilabad")
    decision = ga.decide("ADILABAD", domain="flood_priority")
"""

from agent import (
    decision_agent,
    fastsam_agent,
    gee_agent,
    memory_agent,
    multi_agent,
    planning_agent,
    spatial_analysis_agent,
    vector_agent,
    visual_reasoning_agent,
)


class GeoAgent:
    """Unified facade over the 8-Agent, 5-Domain Geospatial Intelligence & Digitization Platform."""

    def health(self):
        """Return system readiness (models, GEE auth, CUDA GPU, FastSAM-s, MCP, AOIs, tools)."""
        import importlib.util

        gee_cfg = gee_agent.load_gee_config()
        admin_shps = vector_agent.find_admin_shapefiles()
        cuda_ok = False
        gpu_name = None
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        except Exception:
            pass

        return {
            "status": "ok",
            "agents": 8,
            "tools": len(planning_agent.TOOL_REGISTRY),
            "decision_domains": list(decision_agent.ARCHETYPE_CONFIGS.keys()),
            "planner_model": planning_agent.PLANNER_MODEL,
            "vision_model": visual_reasoning_agent.VISION_MODEL,
            "gee_configured": bool(gee_cfg.get("project_id")),
            "india_shapefiles_loaded": bool(admin_shps.get("district")),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "fastsam_ready": importlib.util.find_spec("ultralytics") is not None,
            "mcp_ready": importlib.util.find_spec("mcp") is not None,
        }

    def plan(self, goal, use_llm_rationale=True):
        """Generate a validated multi-agent execution plan for any natural-language request."""
        return planning_agent.create_plan(goal, use_llm_rationale=use_llm_rationale)

    def ask(self, goal, use_vision=True, aoi_gdf=None, aoi_name=None, progress_callback=None):
        """Run the full 8-agent closed-loop pipeline for any natural-language request."""
        plan = planning_agent.create_plan(goal, use_llm_rationale=True)
        if not use_vision:
            plan["steps"] = [s for s in plan["steps"] if s["tool"] != "visual_reasoning"]
        return multi_agent.run_multi_agent(
            goal,
            plan=plan,
            aoi_gdf=aoi_gdf,
            aoi_name=aoi_name,
            progress_callback=progress_callback,
        )

    def decide(self, aoi_name, domain="facility_siting", level=None, weights_override=None):
        """Run Spatial Decision Intelligence directly for an AOI and domain vertical."""
        gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
        return decision_agent.run_decision_analysis(
            gdf,
            match["name"],
            archetype=domain,
            weights_override=weights_override,
        )

    def digitize(
        self,
        aoi_name="SCENE",
        raster_path=None,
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
        min_area_m2=25.0,
    ):
        """Run FastSAM-s GPU digitization on a local GeoTIFF or satellite basemap."""
        aoi_gdf = None
        if aoi_name and str(aoi_name).upper() != "SCENE" and center_lat is None and center_lon is None and bbox_wgs84 is None:
            try:
                aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name)
                aoi_name = match.get("name", aoi_name)
            except Exception:
                aoi_gdf = None

        return fastsam_agent.run_fastsam_digitization(
            raster_path=raster_path,
            aoi_gdf=aoi_gdf,
            aoi_name=aoi_name,
            use_basemap=use_basemap,
            basemap=basemap,
            zoom=zoom,
            center_lat=center_lat,
            center_lon=center_lon,
            bbox_wgs84=bbox_wgs84,
            bboxes=bboxes,
            points=points,
            labels=labels,
            conf=conf,
            iou=iou,
            min_area_m2=min_area_m2,
        )

    def list_aois(self, state_filter=None):
        """List available Indian states and districts from local shapefiles."""
        states, all_districts, by_state = vector_agent.list_states_and_districts()
        if state_filter:
            key = next((s for s in by_state if state_filter.lower() in s.lower()), None)
            return {
                "state": key,
                "districts": by_state.get(key, []) if key else [],
                "total_states": len(states),
            }
        return {
            "total_states": len(states),
            "total_districts": len(all_districts),
            "states": states,
        }

    def history(self, limit=15):
        """Return recent multi-agent run history from SQLite memory."""
        return memory_agent.list_recent_runs(limit=limit)

    def train(self):
        """Calibrate Spatial Decision Intelligence MCDA weights on ground-truth municipal data."""
        from agent import hyderabad_trainer

        return hyderabad_trainer.train_hyderabad_flood_model()

    def spatial(
        self,
        operation,
        layer_a,
        layer_b=None,
        distance_m=500.0,
        dissolve_by=None,
        dissolve_all=False,
        predicate="intersects",
        tag=None,
    ):
        """Run all-in-one vector spatial analysis (buffer, clip, intersection, union, difference, dissolve, spatial_join, nearest, centroid)."""
        return spatial_analysis_agent.run_spatial_analysis(
            operation=operation,
            layer_a=layer_a,
            layer_b=layer_b,
            distance_m=distance_m,
            dissolve_by=dissolve_by,
            dissolve_all=dissolve_all,
            predicate=predicate,
            tag=tag,
        )
