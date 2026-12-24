from pathlib import Path
import json
import time

from agent import (
    band_identifier,
    climate_terrain_agent,
    data_inspector,
    decision_agent,
    fastsam_agent,
    foundation_model_agent,
    gee_agent,
    index_change_agent,
    lulc_agent,
    ndvi_analyzer,
    network_agent,
    poi_agent,
    preprocessor,
    quality_assessor,
    sar_agent,
    spatial_analysis_agent,
    spectral_indices,
    vector_agent,
)


# ==========================================
# GEOSPATIAL AGENT (TOOL EXECUTOR)
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


def _load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def execute_step(step, context):
    """
    Execute a single Geospatial Agent step and update shared `context`.

    Shared context keys maintained across steps:
      - aoi_gdf: GeoDataFrame (extracted district/state or custom vector)
      - aoi_name: str
      - gee_raster: Path (downloaded 6-band GEE GeoTIFF)
      - images: list[dict] ([{"label": ..., "path": ...}]) for Visual Reasoning Agent
      - stats: dict (structured quantitative findings)
      - files: list[str] (paths of generated outputs)
    """
    tool = step["tool"]
    params = step.get("params", {})
    t0 = time.perf_counter()

    summary = ""
    artifacts = []

    if tool == "inspect_local_data":
        data_inspector.main()
        rep = _load_json(OUTPUT_DIR / "LISS3_INSPECTION.json")
        if rep:
            context["stats"]["inspection"] = {
                "total_files": rep.get("total_files"),
                "spatial_alignment": rep.get("spatial_alignment"),
            }
            summary = f"Inspected {rep.get('total_files', 0)} GeoTIFF file(s)."
        artifacts = [
            str(OUTPUT_DIR / "LISS3_INSPECTION.csv"),
            str(OUTPUT_DIR / "LISS3_INSPECTION.json"),
        ]

    elif tool == "quality_assessment":
        quality_assessor.main()
        rep = _load_json(OUTPUT_DIR / "LISS3_QUALITY_REPORT.json")
        if rep:
            qres = rep.get("quality_results", [])
            passed = sum(1 for x in qres if x.get("status") == "PASS")
            context["stats"]["quality_assessment"] = {
                "total_files": len(qres),
                "passed": passed,
                "review": sum(1 for x in qres if x.get("status") == "REVIEW"),
                "errors": sum(1 for x in qres if x.get("status") == "ERROR"),
            }
            summary = f"Quality assessment complete: {passed}/{len(qres)} passed."
        artifacts = [
            str(OUTPUT_DIR / "LISS3_QUALITY_REPORT.csv"),
            str(OUTPUT_DIR / "LISS3_QUALITY_REPORT.json"),
        ]

    elif tool == "identify_bands":
        band_identifier.main()
        rep = _load_json(OUTPUT_DIR / "LISS3_BAND_INVENTORY.json")
        if rep:
            summary = f"Identified {rep.get('total_raster_bands', 0)} raster band(s)."
            context["stats"]["band_identification"] = [
                {
                    "file": b.get("filename"),
                    "identity": b.get("spectral_identity"),
                    "official_band": b.get("official_liss3_band"),
                }
                for b in rep.get("identified_bands", [])
            ]
        artifacts = [
            str(OUTPUT_DIR / "LISS3_BAND_INVENTORY.csv"),
            str(OUTPUT_DIR / "LISS3_BAND_INVENTORY.json"),
        ]

    elif tool == "preprocess_liss3":
        preprocessor.main()
        fcc_png = OUTPUT_DIR / "PREPROCESSED" / "LISS3_FALSE_COLOUR.png"
        if fcc_png.exists():
            context["images"].append({
                "label": "LISS-3 False Colour Composite (R=NIR, G=RED, B=GREEN)",
                "path": str(fcc_png),
            })
        summary = "Created 4-band stack and False Colour Composite."
        artifacts = [
            str(OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif"),
            str(OUTPUT_DIR / "PREPROCESSED" / "LISS3_FALSE_COLOUR.tif"),
            str(fcc_png),
        ]

    elif tool == "analyze_vector":
        aoi_name = params.get("aoi_name")
        level = params.get("level")
        if aoi_name:
            aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
            context["aoi_gdf"] = aoi_gdf
            context["aoi_name"] = match["name"]

            # Export boundary & inspect CRS/area/overlap against local RED band
            ref_targets = vector_agent.list_raster_targets()
            ref_raster = ref_targets[0] if ref_targets else None
            raster_crs = None
            overlaps = None
            overlap_pct = None
            area_km2 = None
            if ref_raster:
                r_poly, raster_crs, *_ = vector_agent._get_raster_bounds_polygon(ref_raster)
                proj_gdf = aoi_gdf.to_crs(raster_crs)
                proj_gdf["geometry"] = proj_gdf.geometry.apply(vector_agent._fix_geometry)
                union_g = proj_gdf.geometry.union_all()
                area_km2 = round(float(union_g.area / 1_000_000.0), 2)
                inter = union_g.intersection(r_poly)
                overlaps = bool(not inter.is_empty)
                overlap_pct = round((inter.area / union_g.area) * 100.0, 2) if (overlaps and union_g.area > 0) else 0.0

                map_path = vector_agent.create_overview_map(
                    proj_gdf, raster_poly=r_poly, crs_label=str(raster_crs)
                )
                context["images"].append({
                    "label": f"AOI Extent Map: {match['name']} vs {ref_raster.name}",
                    "path": str(map_path),
                })
                artifacts.append(str(map_path))

            exports = vector_agent.export_admin_aoi(aoi_gdf, match["name"], raster_crs=raster_crs)
            for p in exports.values():
                if p:
                    artifacts.append(p)

            context["stats"]["vector_aoi"] = {
                "name": match["name"],
                "level": match["level"],
                "state": match["state"],
                "area_km2": area_km2,
                "vector_crs": str(aoi_gdf.crs),
                "overlaps_local_scene": overlaps,
                "overlap_percentage": overlap_pct,
            }
            summary = (
                f"Extracted {match['name']} ({match['state']}), area {area_km2} km², "
                f"overlap with local scene: {overlap_pct}%."
            )
        else:
            vec_res = vector_agent.run_vector_analysis()
            s = vec_res["summary"]
            context["stats"]["vector_aoi"] = s
            ov_map = vec_res.get("overview_map")
            if ov_map and Path(ov_map).exists():
                context["images"].append({"label": "Vector AOI vs Raster Extent", "path": ov_map})
                artifacts.append(ov_map)
            if vec_res.get("clipped_raster"):
                cr_png = vec_res["clipped_raster"].get("quicklook_png")
                if cr_png and Path(cr_png).exists():
                    context["images"].append({"label": "Clipped Satellite AOI", "path": cr_png})
                    artifacts.append(cr_png)
            summary = (
                f"Analyzed {s['vector_file']}: {s['feature_count_valid']} feature(s), "
                f"area {s.get('total_area_km2')} km², CRS status {s['projection_status']}."
            )

    elif tool == "download_gee_imagery":
        aoi_name = params.get("aoi_name") or context.get("aoi_name")
        level = params.get("level")
        sensor_name = params.get("sensor_name", "Sentinel-2 SR (10m)")
        aoi_gdf = context.get("aoi_gdf")
        if aoi_gdf is None and aoi_name:
            aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
            context["aoi_gdf"] = aoi_gdf
            context["aoi_name"] = match["name"]
            aoi_name = match["name"]
        if aoi_gdf is None:
            raise ValueError("No AOI available for Google Earth Engine download.")

        gee_res = gee_agent.download_gee_aoi(
            aoi_gdf,
            aoi_name,
            sensor_name=sensor_name,
            run_ndvi_after=False,
        )
        context["gee_raster"] = Path(gee_res["output_geotiff"])
        context["stats"]["gee_download"] = {
            "sensor": gee_res["sensor"],
            "date_range": gee_res["date_range"],
            "scenes_used": gee_res["scenes_used"],
            "scale_meters": gee_res["scale_meters"],
            "bands": gee_res["bands"],
            "file_size_mb": gee_res["file_size_mb"],
        }
        artifacts = [
            gee_res["output_geotiff"],
            str(OUTPUT_DIR / "GEE" / "GEE_DOWNLOAD_REPORT.json"),
        ]
        summary = (
            f"Downloaded {gee_res['scenes_used']} {gee_res['sensor']} scenes for {aoi_name} "
            f"at {gee_res['scale_meters']} m ({gee_res['file_size_mb']} MB, 6 bands)."
        )

    elif tool == "compute_ndvi":
        aoi_gdf = context.get("aoi_gdf")
        aoi_name = params.get("aoi_name") or context.get("aoi_name")
        gee_raster = context.get("gee_raster")

        if aoi_gdf is not None and aoi_name:
            stack_file = gee_raster if gee_raster else None
            tag = f"{aoi_name}_S2" if stack_file else aoi_name
            rep = ndvi_analyzer.compute_ndvi_for_aoi(
                aoi_gdf,
                aoi_name=tag,
                stack_file=stack_file,
                red_band=3 if stack_file else None,
                nir_band=4 if stack_file else None,
            )
            label = f"Clipped NDVI Map: {tag}"
        else:
            rep = ndvi_analyzer.run_ndvi()
            label = "Full-Scene NDVI Map"

        st = rep["statistics"]
        context["stats"]["ndvi"] = {
            "mean": st["mean"],
            "median": st["median"],
            "min": st["minimum"],
            "max": st["maximum"],
            "vegetated_percentage": st["vegetated_percentage"],
            "vegetated_area_km2": st.get("vegetated_area_km2"),
            "classes": rep.get("land_cover_classes", []),
        }
        png_p = rep["outputs"]["quicklook_png"]
        if Path(png_p).exists():
            context["images"].append({"label": label, "path": png_p})
        artifacts = list(rep["outputs"].values())
        summary = (
            f"NDVI complete: mean {st['mean']:.3f}, median {st['median']:.3f}, "
            f"vegetated (>=0.2): {st['vegetated_percentage']:.1f}%."
        )

    elif tool == "compute_spectral_indices":
        indices = params.get("indices") or list(spectral_indices.INDICES.keys())
        aoi_gdf = context.get("aoi_gdf")
        aoi_name = params.get("aoi_name") or context.get("aoi_name") or "LISS3_SCENE"
        gee_raster = context.get("gee_raster")
        tag = f"{aoi_name}_S2_6B" if gee_raster else aoi_name

        res = spectral_indices.compute_multiple_indices(
            index_names=indices,
            raster_path=gee_raster,
            aoi_gdf=aoi_gdf,
            tag_name=tag,
        )
        context["stats"]["spectral_indices"] = {
            "tag": res["tag"],
            "available_bands": res["available_bands"],
            "summary_rows": res["summary_rows"],
            "skipped": res["skipped"],
        }
        for idx_name, rep in res["computed"].items():
            png_p = rep["outputs"]["quicklook_png"]
            if Path(png_p).exists():
                context["images"].append({
                    "label": f"{idx_name} Map ({tag})",
                    "path": png_p,
                })
            artifacts.append(rep["outputs"]["geotiff"])
            artifacts.append(png_p)
        if res.get("summary_csv"):
            artifacts.append(res["summary_csv"])
        summary = (
            f"Computed {len(res['computed'])} index/indices ({', '.join(res['computed'].keys())})"
            + (f"; skipped {list(res['skipped'].keys())}" if res["skipped"] else "")
            + "."
        )

    elif tool == "compute_lulc":
        aoi_gdf = context.get("aoi_gdf")
        aoi_name = params.get("aoi_name") or context.get("aoi_name")
        level = params.get("level")
        if aoi_gdf is None and aoi_name:
            aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
            context["aoi_gdf"] = aoi_gdf
            context["aoi_name"] = match["name"]
            aoi_name = match["name"]
        if aoi_gdf is None:
            vectors = vector_agent.list_vector_files()
            if not vectors:
                raise ValueError("No AOI found for Dynamic World LULC. Specify an Indian district/state or upload a vector.")
            aoi_gdf = vector_agent.read_vector_file(vectors[0])
            aoi_name = vectors[0].stem

        rep = lulc_agent.run_lulc_analysis(aoi_gdf, aoi_name)
        context["stats"]["lulc"] = {
            "aoi_name": rep["aoi_name"],
            "date_range": rep["date_range"],
            "scenes_used": rep["scenes_used"],
            "total_area_km2": rep["total_area_km2"],
            "dominant_class": rep["dominant_class"],
            "dominant_percentage": rep["dominant_percentage"],
            "classes": rep["classes"],
        }
        png_p = rep["outputs"]["quicklook_png"]
        if Path(png_p).exists():
            context["images"].append({
                "label": f"Dynamic World LULC Map: {aoi_name}",
                "path": png_p,
            })
        artifacts = list(rep["outputs"].values())
        summary = (
            f"Dynamic World LULC complete for {aoi_name}: dominant class "
            f"{rep['dominant_class']} ({rep['dominant_percentage']:.1f}%), "
            f"total {rep['total_area_km2']:,.1f} km² ({rep['scenes_used']} scenes)."
        )

    elif tool == "network_analysis":
        net_type = params.get("network_type", "drive")
        opt = params.get("optimize", "length")
        point_files = network_agent.list_point_files()
        if params.get("points_gdf") is not None:
            pts = params["points_gdf"]
        elif point_files:
            pts = network_agent.load_points_from_file(point_files[0])
        else:
            raise ValueError(
                "No point location file found in data/points/. "
                "Upload a CSV, GeoJSON, GPKG, KML, or Shapefile of points on the Network Analysis page."
            )

        rep = network_agent.compute_shortest_path(pts, network_type=net_type, optimize=opt)
        context["stats"]["network_analysis"] = {
            "network_type": rep["network_type"],
            "optimize_by": rep["optimize_by"],
            "total_distance_km": rep["total_distance_km"],
            "total_travel_time_min": rep["total_travel_time_min"],
            "waypoint_count": rep["waypoint_count"],
            "graph_nodes": rep["graph_nodes"],
            "graph_edges": rep["graph_edges"],
            "legs": rep["legs"],
        }
        map_png = rep["outputs"]["map_png"]
        if Path(map_png).exists():
            context["images"].append({
                "label": f"OSM Shortest Path Map ({net_type})",
                "path": map_png,
            })
        artifacts = list(rep["outputs"].values())
        summary = (
            f"OSM shortest path ({net_type}): {rep['total_distance_km']:.2f} km, "
            f"est. {rep['total_travel_time_min']:.1f} min across {rep['waypoint_count']} point(s)."
        )

    elif tool in ("srtm_dem", "chirps_rainfall", "era5_temperature"):
        aoi_gdf = context.get("aoi_gdf")
        aoi_name = params.get("aoi_name") or context.get("aoi_name")
        level = params.get("level")
        if aoi_gdf is None and aoi_name:
            aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
            context["aoi_gdf"] = aoi_gdf
            context["aoi_name"] = match["name"]
            aoi_name = match["name"]
        if aoi_gdf is None:
            vectors = vector_agent.list_vector_files()
            if not vectors:
                raise ValueError("No AOI found for climate/terrain analysis. Specify an Indian district/state or upload a vector.")
            aoi_gdf = vector_agent.read_vector_file(vectors[0])
            aoi_name = vectors[0].stem

        if tool == "srtm_dem":
            rep = climate_terrain_agent.run_terrain_analysis(aoi_gdf, aoi_name)
            context["stats"]["terrain_dem"] = rep
            context["images"].append({"label": f"SRTM DEM Elevation: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = f"SRTM DEM: {rep['elevation_min_m']:.0f}–{rep['elevation_max_m']:.0f} m (mean {rep['elevation_mean_m']:.0f} m, slope {rep['slope_mean_deg']:.1f}°)."
        elif tool == "chirps_rainfall":
            rep = climate_terrain_agent.run_rainfall_analysis(aoi_gdf, aoi_name)
            context["stats"]["rainfall"] = rep
            context["images"].append({"label": f"CHIRPS Rainfall: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = f"CHIRPS Rainfall: mean {rep['rainfall_total_mean_mm']:.1f} mm ({rep['days_count']} days, {rep['rainfall_mean_daily_mm']:.2f} mm/day)."
        else:
            rep = climate_terrain_agent.run_temperature_analysis(aoi_gdf, aoi_name)
            context["stats"]["temperature"] = rep
            context["images"].append({"label": f"ERA5-Land Temp: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = f"ERA5-Land Temp: mean {rep['temp_mean_c']:.1f}°C (min {rep['temp_min_c']:.1f}°C, max {rep['temp_max_c']:.1f}°C)."

    elif tool in ("alphaearth_change", "alphaearth_clustering", "open_buildings"):
        aoi_gdf = context.get("aoi_gdf")
        aoi_name = params.get("aoi_name") or context.get("aoi_name")
        level = params.get("level")
        if aoi_gdf is None and aoi_name:
            aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
            context["aoi_gdf"] = aoi_gdf
            context["aoi_name"] = match["name"]
            aoi_name = match["name"]
        if aoi_gdf is None:
            vectors = vector_agent.list_vector_files()
            if not vectors:
                raise ValueError("No AOI found for Foundation Model analysis. Specify a place or upload a vector.")
            aoi_gdf = vector_agent.read_vector_file(vectors[0])
            aoi_name = vectors[0].stem

        if tool == "alphaearth_change":
            rep = foundation_model_agent.run_alphaearth_change(aoi_gdf, aoi_name)
            context["stats"]["alphaearth_change"] = rep
            context["images"].append({"label": f"AlphaEarth Change: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            st_c = rep["statistics"]
            summary = (
                f"AlphaEarth Change ({rep['year_start']}→{rep['year_end']}): mean {st_c['mean']:.3f}, "
                f"hotspots {st_c['hotspot_area_km2']:,.1f} km² ({st_c['hotspot_percentage']:.1f}%)."
            )
        elif tool == "alphaearth_clustering":
            rep = foundation_model_agent.run_alphaearth_clustering(aoi_gdf, aoi_name)
            context["stats"]["alphaearth_clustering"] = rep
            context["images"].append({"label": f"AlphaEarth Clusters: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = f"AlphaEarth K-Means: {rep['n_clusters']} zones across {rep['total_area_km2']:,.1f} km²."
        else:
            rep = foundation_model_agent.run_open_buildings_analysis(aoi_gdf, aoi_name)
            context["stats"]["open_buildings"] = rep
            context["images"].append({"label": f"Open Buildings Growth: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            fp_info = rep.get("footprints_geojson_info") or {}
            fp_note = (
                f", GeoJSON: {fp_info['exported_count']:,} building polygons ({fp_info['scope']})"
                if fp_info.get("exported_count") is not None else ""
            )
            summary = (
                f"Open Buildings ({rep['year_start']}→{rep['year_end']}): "
                f"{rep['stats_start']['built_footprint_km2']:.2f} → {rep['stats_end']['built_footprint_km2']:.2f} km², "
                f"max height {rep['stats_end']['max_height_m']:.1f} m{fp_note}."
            )

    elif tool in ("find_pois", "compute_index_change", "sar_flood", "decision_intelligence"):
        aoi_gdf = context.get("aoi_gdf")
        aoi_name = params.get("aoi_name") or context.get("aoi_name")
        level = params.get("level")
        if aoi_gdf is None and aoi_name:
            aoi_gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
            context["aoi_gdf"] = aoi_gdf
            context["aoi_name"] = match["name"]
            aoi_name = match["name"]
        if aoi_gdf is None:
            vectors = vector_agent.list_vector_files()
            if not vectors:
                raise ValueError(f"No AOI found for `{tool}`. Specify a place or upload a vector.")
            aoi_gdf = vector_agent.read_vector_file(vectors[0])
            aoi_name = vectors[0].stem

        if tool == "find_pois":
            cat = params.get("category", "hospitals")
            rep = poi_agent.find_pois(aoi_gdf, aoi_name, category=cat)
            context["stats"]["pois"] = rep
            context["images"].append({"label": f"OSM POIs ({cat}): {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = f"Found {rep['poi_count']:,} OSM `{cat}` POI(s) in {aoi_name} ({rep['density_per_km2']:.2f}/km², via {rep['engine']})."
        elif tool == "compute_index_change":
            ic_idx = params.get("index_type", "NDVI")
            y1 = params.get("year_start", 2020)
            y2 = params.get("year_end", 2025)
            rep = index_change_agent.run_index_change(aoi_gdf, aoi_name, index_type=ic_idx, year_start=y1, year_end=y2)
            context["stats"]["index_change"] = rep
            context["images"].append({"label": f"{rep['formula']}: {aoi_name} ({y1}→{y2})", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            st_ic = rep["statistics"]
            summary = f"{rep['formula']} ({y1}→{y2}): mean {st_ic['mean']:+.4f}, range [{st_ic['min']:.3f}, {st_ic['max']:.3f}], scale {rep['scale_meters']} m."
        elif tool == "sar_flood":
            rep = sar_agent.run_sar_flood_analysis(aoi_gdf, aoi_name)
            context["stats"]["sar_flood"] = rep
            context["images"].append({"label": f"Sentinel-1 SAR Flood: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            st_s = rep["statistics"]
            summary = (
                f"Sentinel-1 SAR ({rep['scenes_post']} scenes): water/flood {st_s['water_or_flood_km2']:,.2f} km² "
                f"({st_s['water_or_flood_pct']:.2f}%), VV mean {st_s['vv_mean_db']:.1f} dB."
            )
        elif tool == "fastsam_digitize":
            raster_path = params.get("raster_path") or context.get("raster_path")
            rep = fastsam_agent.run_fastsam_digitization(
                raster_path=raster_path,
                aoi_gdf=aoi_gdf,
                aoi_name=aoi_name,
                use_basemap=params.get("use_basemap", False),
                basemap=params.get("basemap", "esri_imagery"),
                zoom=params.get("zoom", 17),
                bboxes=params.get("bboxes"),
                points=params.get("points"),
                labels=params.get("labels"),
            )
            context["stats"]["fastsam_digitize"] = rep
            context["images"].append({"label": f"FastSAM-s Digitized: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = (
                f"FastSAM-s ({rep['device']}): digitized {rep['polygon_count']} polygon(s) "
                f"({rep['total_area_km2']:.4f} km²) from {Path(rep['source_raster']).name}."
            )
        elif tool == "spatial_analysis":
            rep = spatial_analysis_agent.run_spatial_analysis(
                operation=params.get("operation", "buffer"),
                layer_a=params.get("layer_a") or aoi_gdf,
                layer_b=params.get("layer_b"),
                distance_m=float(params.get("distance_m", 500.0)),
                dissolve_by=params.get("dissolve_by"),
                dissolve_all=bool(params.get("dissolve_all", False)),
                predicate=params.get("predicate", "intersects"),
                tag=params.get("tag") or aoi_name,
            )
            context["stats"]["spatial_analysis"] = rep
            context["images"].append({"label": f"Spatial {rep['operation'].upper()}: {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            summary = f"Spatial {rep['operation']}: {rep['output_features']} feature(s), {rep['total_area_km2']:.4f} km²."
        else:
            arch = params.get("archetype", "facility_siting")
            rep = decision_agent.run_decision_analysis(
                aoi_gdf, aoi_name, archetype=arch, files=context.get("files"), stats=context.get("stats")
            )
            context["stats"]["decision_intelligence"] = rep
            context["images"].append({"label": f"Decision Intelligence ({arch}): {aoi_name}", "path": rep["outputs"]["quicklook_png"]})
            artifacts = list(rep["outputs"].values())
            top1 = rep["top_recommendations"][0] if rep.get("top_recommendations") else {}
            summary = (
                f"Decision `{arch}`: {rep['feasible_zones']}/{rep['total_zones']} feasible zones, "
                f"Top-1 `{top1.get('zone_id', '—')}` (score {top1.get('priority_score', 0):.3f}, "
                f"robustness {rep['top1_sensitivity_robustness_pct']:.0f}%)."
            )

    else:
        raise ValueError(f"Geospatial Agent received unknown tool: {tool}")

    duration = round(time.perf_counter() - t0, 2)
    context["files"].extend(artifacts)

    return {
        "step": step["step"],
        "agent": "geospatial_agent",
        "tool": tool,
        "status": "SUCCESS",
        "duration_s": duration,
        "summary": summary,
        "artifacts": artifacts,
    }
