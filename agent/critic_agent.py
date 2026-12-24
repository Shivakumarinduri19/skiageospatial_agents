from pathlib import Path
import time

import numpy as np
import rasterio


# ==========================================
# CRITIC & VERIFICATION AGENT
# (Self-Agentic Guardrail & Retry Signals)
# ==========================================

def run_critic_verification(stats, context):
    """
    Programmatically verify Geospatial Agent outputs for scientific bounds,
    completeness, nodata integrity (e.g., catching dropped Water=0 class!),
    and AOI-area consistency.

    Returns:
        {
            "agent": "critic_agent",
            "verdict": "PASS" | "WARN" | "FAIL",
            "confidence": float (0..1),
            "checks": list[dict],
            "retry_suggestions": list[str],
            "duration_s": float,
            "summary": str,
        }
    """
    t0 = time.perf_counter()
    checks = []
    retries = []

    def add_check(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    # 1. Vector AOI checks
    va = stats.get("vector_aoi")
    if va:
        area = va.get("area_km2") or va.get("total_area_km2")
        if area and area > 0:
            add_check("AOI Area Positive", "PASS", f"{area:,.2f} km²")
        else:
            add_check("AOI Area Positive", "WARN", f"Area unavailable or zero ({area}).")
        if va.get("vector_crs"):
            add_check("Vector CRS Defined", "PASS", str(va["vector_crs"]))
        else:
            add_check("Vector CRS Defined", "FAIL", "Missing CRS definition on AOI vector.")
        ov = va.get("overlap_percentage")
        if ov is not None and ov == 0.0 and not stats.get("gee_download") and not stats.get("lulc"):
            add_check("Local Scene Overlap", "WARN", "0% overlap with local scene — switch to GEE.")
            retries.append("switch_to_gee")

    # 2. NDVI bounds check
    ndvi = stats.get("ndvi")
    if ndvi:
        mn, mx, mean_v = ndvi.get("min"), ndvi.get("max"), ndvi.get("mean")
        if mn is not None and mx is not None and -1.001 <= mn <= mx <= 1.001:
            add_check("NDVI Range [-1, 1]", "PASS", f"[{mn:.3f}, {mx:.3f}], mean={mean_v:.3f}")
        else:
            add_check("NDVI Range [-1, 1]", "FAIL", f"Out-of-bounds NDVI: [{mn}, {mx}]")
        if ndvi.get("vegetated_percentage") is not None:
            add_check("NDVI Vegetation Share", "PASS", f"{ndvi['vegetated_percentage']:.1f}% vegetated (>=0.2)")

    # 3. Spectral indices bounds check
    si = stats.get("spectral_indices")
    if si:
        rows = si.get("summary_rows", [])
        if rows:
            bad = []
            for r in rows:
                idx = r["index"]
                lim = 1.501 if idx == "SAVI" else (5.001 if idx == "MSI" else 1.001)
                lo_lim = -0.001 if idx == "MSI" else -lim
                if not (lo_lim <= r["min"] <= r["max"] <= lim):
                    bad.append(f"{idx}:[{r['min']},{r['max']}]")
            if not bad:
                add_check("Spectral Index Bounds", "PASS", f"All {len(rows)} computed index/indices within valid range.")
            else:
                add_check("Spectral Index Bounds", "FAIL", f"Out of range: {', '.join(bad)}")
        if si.get("skipped"):
            add_check("Skipped Indices", "WARN", f"Skipped {list(si['skipped'].keys())} (missing bands).")

    # 4. Dynamic World LULC integrity check (catches dropped Water=0 bug!)
    lulc = stats.get("lulc")
    if lulc:
        classes = lulc.get("classes", [])
        pct_sum = sum(float(c.get("percentage", 0.0)) for c in classes)
        if 98.0 <= pct_sum <= 102.0:
            add_check("LULC Class % Sum", "PASS", f"{pct_sum:.2f}%")
        else:
            add_check("LULC Class % Sum", "FAIL", f"Percentages sum to {pct_sum:.2f}% (expected ~100%).")

        # Verify Water class (0) exists in GeoTIFF if GEE reported Water >= 0.5%
        water_stat = next((c for c in classes if c.get("class_id") == 0), None)
        lulc_tifs = [p for p in context.get("files", []) if "lulc_" in Path(p).name.lower() and p.lower().endswith(".tif")]
        if water_stat and water_stat.get("percentage", 0) >= 0.5 and lulc_tifs and Path(lulc_tifs[-1]).exists():
            with rasterio.open(lulc_tifs[-1]) as src:
                arr = src.read(1)
            has_water_px = bool(np.any(arr == 0))
            if has_water_px:
                add_check("LULC Water Class Preserved", "PASS", f"Class 0 (Water) present in GeoTIFF ({water_stat['percentage']:.2f}%).")
            else:
                add_check("LULC Water Class Preserved", "FAIL", "Water (class 0) reported by GEE but missing from GeoTIFF!")
                retries.append("reexport_lulc_water_safe")

    # 5. Terrain / Climate sanity checks
    dem = stats.get("terrain_dem")
    if dem:
        if -500 <= dem["elevation_min_m"] <= dem["elevation_max_m"] <= 9000:
            add_check("DEM Elevation Sanity", "PASS", f"{dem['elevation_min_m']:.0f}–{dem['elevation_max_m']:.0f} m (mean slope {dem['slope_mean_deg']:.1f}°)")
        else:
            add_check("DEM Elevation Sanity", "FAIL", f"Implausible elevation: {dem['elevation_min_m']}–{dem['elevation_max_m']} m")

    rain = stats.get("rainfall")
    if rain:
        if 0 <= rain["rainfall_total_min_mm"] <= rain["rainfall_total_max_mm"] <= 15000:
            add_check("CHIRPS Rainfall Sanity", "PASS", f"Mean {rain['rainfall_total_mean_mm']:.1f} mm ({rain['days_count']} days)")
        else:
            add_check("CHIRPS Rainfall Sanity", "WARN", f"Unusual rainfall range: {rain['rainfall_total_min_mm']}–{rain['rainfall_total_max_mm']} mm")

    temp = stats.get("temperature")
    if temp:
        if -50 <= temp["temp_min_c"] <= temp["temp_max_c"] <= 60:
            add_check("ERA5 Temperature Sanity", "PASS", f"Mean {temp['temp_mean_c']:.1f}°C ({temp['temp_min_c']:.1f}–{temp['temp_max_c']:.1f}°C)")
        else:
            add_check("ERA5 Temperature Sanity", "WARN", f"Unusual temp range: {temp['temp_min_c']}–{temp['temp_max_c']}°C")

    # 6. Network route check
    net = stats.get("network_analysis")
    if net:
        if net.get("total_distance_km", 0) > 0 and net.get("waypoint_count", 0) >= 2:
            add_check("OSM Shortest Path Valid", "PASS", f"{net['total_distance_km']:.2f} km across {net['waypoint_count']} waypoints")
        else:
            add_check("OSM Shortest Path Valid", "FAIL", "Invalid zero-distance route or missing waypoints.")

    # 7. Foundation Model checks (AlphaEarth + Open Buildings)
    aec = stats.get("alphaearth_change")
    if aec:
        st_c = aec["statistics"]
        if 0.0 <= st_c["min"] <= st_c["max"] <= 2.001:
            add_check("AlphaEarth Cosine Change [0, 2]", "PASS", f"mean={st_c['mean']:.3f}, hotspots={st_c['hotspot_percentage']:.1f}%")
        else:
            add_check("AlphaEarth Cosine Change [0, 2]", "FAIL", f"Invalid cosine distance: [{st_c['min']}, {st_c['max']}]")

    aecl = stats.get("alphaearth_clustering")
    if aecl:
        clusters = aecl.get("clusters", [])
        pct_s = sum(float(r.get("percentage", 0)) for r in clusters)
        if 98.0 <= pct_s <= 102.0:
            add_check("AlphaEarth Cluster % Sum", "PASS", f"{pct_s:.2f}% ({aecl['n_clusters']} zones)")
        else:
            add_check("AlphaEarth Cluster % Sum", "FAIL", f"Cluster % sums to {pct_s:.2f}%")

        # Verify Cluster 0 is preserved in GeoTIFF (catches silent nodata=0 drop!)
        c0_stat = next((r for r in clusters if r.get("cluster_id") == 0), None)
        ae_tifs = [
            p for p in context.get("files", [])
            if "alphaearth_clusters" in Path(p).name.lower() and p.lower().endswith(".tif")
        ]
        if c0_stat and c0_stat.get("percentage", 0) >= 0.5 and ae_tifs and Path(ae_tifs[-1]).exists():
            with rasterio.open(ae_tifs[-1]) as src:
                arr = src.read(1)
            if bool(np.any(arr == 0)):
                add_check(
                    "AlphaEarth Cluster 0 Preserved",
                    "PASS",
                    f"Cluster 0 present in GeoTIFF ({c0_stat['percentage']:.2f}%).",
                )
            else:
                add_check(
                    "AlphaEarth Cluster 0 Preserved",
                    "FAIL",
                    "Cluster 0 reported by GEE but missing from GeoTIFF!",
                )
                retries.append("reexport_ae_cluster_zero_safe")

    ob = stats.get("open_buildings")
    if ob:
        s2 = ob["stats_end"]
        if s2["estimated_buildings"] >= 0 and 0 <= s2["max_height_m"] <= 1000:
            add_check("Open Buildings Sanity", "PASS", f"Est. {s2['estimated_buildings']:,} buildings, max height {s2['max_height_m']:.1f} m")
        else:
            add_check("Open Buildings Sanity", "WARN", f"Unusual Open Buildings stats: {s2}")
        ob_scale = ob.get("scale_meters")
        if ob_scale is not None and ob_scale >= 50:
            add_check(
                "Open Buildings Scale Caveat",
                "WARN",
                f"Aggregated at {ob_scale} m; building count is a coarse estimate (prefer built_footprint_km2 / max_height_m or V3 polygons).",
            )

    # 8. OSM POIs & Bi-temporal Index Change checks
    pois = stats.get("pois")
    if pois:
        cnt = pois.get("poi_count", -1)
        if cnt >= 0:
            add_check("OSM POIs Query Valid", "PASS", f"{cnt:,} `{pois.get('category')}` POI(s) via {pois.get('engine')}.")
        else:
            add_check("OSM POIs Query Valid", "FAIL", f"Invalid POI count: {cnt}")

    ic = stats.get("index_change")
    if ic:
        st_ic = ic.get("statistics", {})
        if -2.001 <= st_ic.get("min", -3) <= st_ic.get("max", 3) <= 2.001:
            add_check("Index Change Bounds [-2, 2]", "PASS", f"{ic.get('formula')}: [{st_ic['min']:.3f}, {st_ic['max']:.3f}], dtype={ic.get('dtype')}")
        else:
            add_check("Index Change Bounds [-2, 2]", "FAIL", f"Out-of-bounds index change: [{st_ic.get('min')}, {st_ic.get('max')}]")
        ic_sum = sum(float(r.get("percentage", 0.0)) for r in ic.get("classes", []))
        if 98.0 <= ic_sum <= 102.0:
            add_check("Index Change Class % Sum", "PASS", f"{ic_sum:.2f}%")
        else:
            add_check("Index Change Class % Sum", "FAIL", f"Percentages sum to {ic_sum:.2f}%")

    sar = stats.get("sar_flood")
    if sar:
        st_s = sar.get("statistics", {})
        if -40.0 <= st_s.get("vv_mean_db", -99) <= 10.0:
            add_check("Sentinel-1 SAR Backscatter", "PASS", f"VV mean={st_s['vv_mean_db']:.1f} dB, water/flood={st_s['water_or_flood_pct']:.2f}%.")
        else:
            add_check("Sentinel-1 SAR Backscatter", "WARN", f"Unusual SAR VV mean: {st_s.get('vv_mean_db')} dB")

    # 8b. Decision Intelligence check
    di = stats.get("decision_intelligence")
    if di:
        if di.get("feasible_zones", 0) > 0 and len(di.get("evidence_layers_fused", [])) >= 2:
            add_check(
                "Decision Intelligence Validated",
                "PASS",
                f"{di['feasible_zones']}/{di['total_zones']} feasible zones, {len(di['evidence_layers_fused'])} layers fused, Top-1 robustness {di['top1_sensitivity_robustness_pct']:.0f}%.",
            )
        else:
            add_check(
                "Decision Intelligence Validated",
                "WARN",
                f"Low evidence or zero feasible zones ({di.get('feasible_zones')}, layers={di.get('evidence_layers_fused')}).",
            )

    # 8c. FastSAM-s Digitization check
    fs = stats.get("fastsam_digitize")
    if fs:
        cnt = int(fs.get("polygon_count", 0))
        if fs.get("status") == "SUCCESS" and cnt > 0:
            add_check(
                "FastSAM-s Digitization Validated",
                "PASS",
                f"{cnt} polygon(s) digitized ({fs.get('total_area_km2', 0):.4f} km²) on {fs.get('device')}.",
            )
        else:
            add_check(
                "FastSAM-s Digitization Validated",
                "WARN",
                f"Zero polygons digitized on {fs.get('device')} — try higher zoom or lower conf.",
            )

    # 9. Output artifact integrity check (exists & non-empty)
    files = list(dict.fromkeys(context.get("files", [])))
    if files:
        missing_or_empty = [
            Path(p).name for p in files
            if not Path(p).exists() or Path(p).stat().st_size == 0
        ]
        if not missing_or_empty:
            add_check("Output Artifacts Integrity", "PASS", f"All {len(files)} file(s) exist and are non-empty.")
        else:
            add_check("Output Artifacts Integrity", "FAIL", f"Missing/empty: {', '.join(missing_or_empty[:5])}")

    # Compute overall verdict & confidence
    fails = sum(1 for c in checks if c["status"] == "FAIL")
    warns = sum(1 for c in checks if c["status"] == "WARN")
    passes = sum(1 for c in checks if c["status"] == "PASS")
    total = max(1, len(checks))

    verdict = "FAIL" if fails > 0 else ("WARN" if warns > 0 else "PASS")
    confidence = round(max(0.0, min(1.0, (passes + 0.5 * warns) / total)), 2)
    duration = round(time.perf_counter() - t0, 2)

    return {
        "agent": "critic_agent",
        "tool": "critic_verification",
        "status": "SUCCESS",
        "verdict": verdict,
        "confidence": confidence,
        "checks": checks,
        "retry_suggestions": list(dict.fromkeys(retries)),
        "duration_s": duration,
        "summary": f"Critic verdict: {verdict} ({passes}/{len(checks)} passed, {warns} warn, {fails} fail, confidence {confidence:.0%}).",
    }
