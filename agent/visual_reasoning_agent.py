from pathlib import Path
import io
import json
import re
import time

import numpy as np
from PIL import Image

from agent import workflow_executor


# ==========================================
# VISUAL REASONING AGENT
# ==========================================

VISION_MODEL = "qwen3.5:4b"
MAX_IMAGES = 2
MAX_IMAGE_DIM = 768

VISUAL_SYSTEM_PROMPT = """
You are a Geospatial Visual Reasoning Agent specializing in satellite remote sensing map interpretation.

You are given:
1. One or more actual satellite/spectral index map images (PNG).
2. Quantitative statistics computed by the Geospatial Agent.

Analyze what you ACTUALLY SEE in the images and cross-check it with the numbers.
Never invent place names, dates, or values that aren't visible or supplied.

Return your response in clean Markdown with these exact sections:

### Spatial Patterns Observed
### Visual Quality & Artifacts Check
### Cross-Check vs Statistics
### Actionable Recommendations
"""


def _prepare_image_bytes(image_path):
    """Resize large PNGs to <= MAX_IMAGE_DIM (768px) for fast local vision inference."""
    p = Path(image_path)
    with Image.open(p) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = min(1.0, MAX_IMAGE_DIM / max(w, h))
        if scale < 1.0:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def _compute_image_diagnostics(image_path):
    """Lightweight pixel diagnostics so visual QA has objective backing."""
    p = Path(image_path)
    with Image.open(p) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    brightness = arr.mean(axis=2)
    # Dark border / nodata proxy
    dark_pct = round(float(np.mean(brightness < 35) * 100.0), 1)
    bright_pct = round(float(np.mean(brightness > 235) * 100.0), 1)
    green_dom_pct = round(
        float(np.mean((arr[:, :, 1] > arr[:, :, 0] + 15) & (arr[:, :, 1] > arr[:, :, 2] + 15)) * 100.0), 1
    )
    red_dom_pct = round(
        float(np.mean((arr[:, :, 0] > arr[:, :, 1] + 25) & (arr[:, :, 0] > arr[:, :, 2] + 25)) * 100.0), 1
    )
    return {
        "file": p.name,
        "resolution_px": f"{w}x{h}",
        "dark_or_background_pct": dark_pct,
        "near_white_or_margin_pct": bright_pct,
        "green_dominant_pct": green_dom_pct,
        "red_dominant_pct": red_dom_pct,
    }


def _select_best_images(images):
    """Prioritize spectral/NDVI/FCC maps over plain bounding-box maps, up to MAX_IMAGES."""
    if not images:
        return []
    priority = []
    for item in images:
        p = Path(item["path"])
        if not p.exists():
            continue
        lbl = item["label"].lower()
        score = 5
        if any(k in lbl for k in ("ndvi", "lulc", "shortest path", "route", "alphaearth", "buildings", "pois", "Δ", "dnbr")):
            score = 1
        elif "false colour" in lbl or "ndwi" in lbl or "evi" in lbl or "ndbi" in lbl:
            score = 2
        elif "clipped" in lbl:
            score = 3
        elif "extent" in lbl:
            score = 4
        priority.append((score, item))
    priority.sort(key=lambda x: x[0])
    return [x[1] for x in priority[:MAX_IMAGES]]


def _summarize_stats_for_vision(stats):
    """Build a compact, valid-JSON stats summary without slicing mid-key."""
    summary = {}
    if stats.get("vector_aoi"):
        va = stats["vector_aoi"]
        summary["vector_aoi"] = {
            "aoi_name": va.get("aoi_name"),
            "area_km2": va.get("area_km2") or va.get("total_area_km2"),
            "crs": va.get("vector_crs"),
            "overlap_pct": va.get("overlap_percentage"),
        }
    if stats.get("ndvi"):
        nd = stats["ndvi"]
        summary["ndvi"] = {
            "min": nd.get("min"),
            "max": nd.get("max"),
            "mean": nd.get("mean"),
            "vegetated_pct": nd.get("vegetated_percentage"),
        }
    if stats.get("spectral_indices"):
        rows = stats["spectral_indices"].get("summary_rows", [])
        summary["spectral_indices"] = [
            {"index": r.get("index"), "mean": r.get("mean"), "min": r.get("min"), "max": r.get("max")}
            for r in rows[:9]
        ]
    if stats.get("lulc"):
        lu = stats["lulc"]
        summary["lulc"] = {
            "dominant_class": lu.get("dominant_class"),
            "total_area_km2": lu.get("total_area_km2"),
            "top_classes": [
                {"class": c.get("class_name"), "pct": c.get("percentage"), "km2": c.get("area_km2")}
                for c in sorted(lu.get("classes", []), key=lambda x: x.get("percentage", 0), reverse=True)[:5]
            ],
        }
    if stats.get("terrain_dem"):
        d = stats["terrain_dem"]
        summary["terrain_dem"] = {
            "elev_min_m": d.get("elevation_min_m"),
            "elev_mean_m": d.get("elevation_mean_m"),
            "elev_max_m": d.get("elevation_max_m"),
            "slope_mean_deg": d.get("slope_mean_deg"),
        }
    if stats.get("rainfall"):
        r = stats["rainfall"]
        summary["rainfall"] = {
            "mean_total_mm": r.get("rainfall_total_mean_mm"),
            "days": r.get("days_count"),
            "mean_daily_mm": r.get("rainfall_mean_daily_mm"),
        }
    if stats.get("temperature"):
        t = stats["temperature"]
        summary["temperature"] = {
            "mean_c": t.get("temp_mean_c"),
            "min_c": t.get("temp_min_c"),
            "max_c": t.get("temp_max_c"),
        }
    if stats.get("network_analysis"):
        n = stats["network_analysis"]
        summary["network_analysis"] = {
            "distance_km": n.get("total_distance_km"),
            "waypoints": n.get("waypoint_count"),
            "engine": n.get("engine"),
        }
    if stats.get("alphaearth_change"):
        aec = stats["alphaearth_change"]
        st_c = aec.get("statistics", {})
        summary["alphaearth_change"] = {
            "years": f"{aec.get('year_start')}->{aec.get('year_end')}",
            "scale_m": aec.get("scale_meters"),
            "mean": st_c.get("mean"),
            "p95": st_c.get("p95"),
            "hotspot_km2": st_c.get("hotspot_area_km2"),
            "hotspot_pct": st_c.get("hotspot_percentage"),
        }
    if stats.get("alphaearth_clustering"):
        aecl = stats["alphaearth_clustering"]
        summary["alphaearth_clustering"] = {
            "year": aecl.get("year"),
            "n_clusters": aecl.get("n_clusters"),
            "total_km2": aecl.get("total_area_km2"),
            "zones": [
                {"label": z.get("label"), "pct": z.get("percentage"), "km2": z.get("area_km2")}
                for z in aecl.get("clusters", [])[:6]
            ],
        }
    if stats.get("open_buildings"):
        ob = stats["open_buildings"]
        summary["open_buildings"] = {
            "years": f"{ob.get('year_start')}->{ob.get('year_end')}",
            "scale_m": ob.get("scale_meters"),
            "footprint_start_km2": ob.get("stats_start", {}).get("built_footprint_km2"),
            "footprint_end_km2": ob.get("stats_end", {}).get("built_footprint_km2"),
            "max_height_end_m": ob.get("stats_end", {}).get("max_height_m"),
            "growth_pct": ob.get("building_growth_pct"),
        }
    if stats.get("pois"):
        p = stats["pois"]
        summary["pois"] = {
            "category": p.get("category"),
            "count": p.get("poi_count"),
            "density_per_km2": p.get("density_per_km2"),
            "sample_names": p.get("sample_names", [])[:5],
        }
    if stats.get("index_change"):
        ic = stats["index_change"]
        summary["index_change"] = {
            "formula": ic.get("formula"),
            "years": f"{ic.get('year_start')}->{ic.get('year_end')}",
            "scale_m": ic.get("scale_meters"),
            "mean": ic.get("statistics", {}).get("mean"),
            "min": ic.get("statistics", {}).get("min"),
            "max": ic.get("statistics", {}).get("max"),
        }
    if not summary:
        return json.dumps({k: v for k, v in list(stats.items())[:6]}, indent=2, default=str)[:3000]
    return json.dumps(summary, indent=2, default=str)


def _fallback_quantitative_analysis(selected_images, diagnostics, stats):
    lines = [
        "### Spatial Patterns Observed",
        f"- Inspected {len(selected_images)} map product(s) using automated image diagnostics (vision LLM unavailable).",
    ]
    for d in diagnostics:
        lines.append(
            f"- **{d['file']}** ({d['resolution_px']}): "
            f"{d['green_dominant_pct']}% green-dominant, "
            f"{d['red_dominant_pct']}% red-dominant, "
            f"{d['dark_or_background_pct']}% dark/nodata background."
        )
    lines.extend([
        "",
        "### Visual Quality & Artifacts Check",
        "- All inspected PNG maps loaded cleanly without corruption.",
        "",
        "### Cross-Check vs Statistics",
        f"```json\n{json.dumps(stats, indent=2, default=str)[:1800]}\n```",
        "",
        "### Actionable Recommendations",
        f"- Start Ollama with `{VISION_MODEL}` available to enable full multimodal visual reasoning.",
    ])
    return "\n".join(lines)


def run_visual_reasoning(user_goal, images, stats, model_name=None):
    """
    Inspect generated satellite/index map images with local vision LLM (`qwen3.5:4b`)
    alongside quantitative stats produced by the Geospatial Agent.
    """
    t0 = time.perf_counter()
    model = model_name or VISION_MODEL

    selected = _select_best_images(images)
    diagnostics = [_compute_image_diagnostics(item["path"]) for item in selected]

    if not selected:
        duration = round(time.perf_counter() - t0, 2)
        return {
            "agent": "visual_reasoning_agent",
            "tool": "visual_reasoning",
            "model": model,
            "mode": "STATS_ONLY",
            "status": "SUCCESS",
            "duration_s": duration,
            "inspected_images": [],
            "diagnostics": [],
            "summary": "No map PNGs were produced; completed quantitative summary only.",
            "analysis_markdown": (
                "### Quantitative Summary\n\n"
                "No visual map images were generated for this run. "
                "Here are the computed statistics:\n\n"
                f"```json\n{json.dumps(stats, indent=2, default=str)[:2000]}\n```"
            ),
        }

    image_payloads = [_prepare_image_bytes(item["path"]) for item in selected]
    image_labels = "\n".join(
        f"- Image {i + 1}: {item['label']} ({Path(item['path']).name})"
        for i, item in enumerate(selected)
    )

    user_content = (
        f"USER GOAL:\n{user_goal}\n\n"
        f"ATTACHED IMAGES:\n{image_labels}\n\n"
        f"IMAGE PIXEL DIAGNOSTICS:\n{json.dumps(diagnostics, indent=2)}\n\n"
        f"QUANTITATIVE STATS FROM GEOSPATIAL AGENT:\n"
        f"{_summarize_stats_for_vision(stats)}\n\n"
        "Inspect every attached image carefully and provide grounded visual reasoning."
    )

    mode = "VISION_LLM"
    analysis_md = ""
    try:
        client = workflow_executor.get_ollama_client()
        resp = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": VISUAL_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": user_content,
                    "images": image_payloads,
                },
            ],
            think=False,
            options={"temperature": 0.2},
        )
        analysis_md = resp["message"]["content"] or ""
        analysis_md = re.sub(r"<think>.*?</think>", "", analysis_md, flags=re.DOTALL | re.IGNORECASE)
        if "</think>" in analysis_md:
            analysis_md = analysis_md.split("</think>")[-1]
        analysis_md = analysis_md.strip()
        if not analysis_md:
            raise ValueError("Vision LLM returned an empty response.")
    except Exception:
        mode = "QUANTITATIVE_FALLBACK"
        analysis_md = _fallback_quantitative_analysis(selected, diagnostics, stats)

    duration = round(time.perf_counter() - t0, 2)
    return {
        "agent": "visual_reasoning_agent",
        "tool": "visual_reasoning",
        "model": model if mode == "VISION_LLM" else "pixel_diagnostics",
        "mode": mode,
        "status": "SUCCESS",
        "duration_s": duration,
        "inspected_images": [item["path"] for item in selected],
        "inspected_labels": [item["label"] for item in selected],
        "diagnostics": diagnostics,
        "summary": (
            f"Visually inspected {len(selected)} map image(s) using {model}."
            if mode == "VISION_LLM"
            else f"Completed image diagnostics on {len(selected)} map(s) (vision LLM fallback)."
        ),
        "analysis_markdown": analysis_md,
    }
