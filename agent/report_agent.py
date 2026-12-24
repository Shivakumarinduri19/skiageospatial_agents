from pathlib import Path
import base64
import html
import json


# ==========================================
# REPORT SYNTHESIS AGENT
# (JSON + Markdown + Printable HTML Brief)
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
MULTI_AGENT_DIR = OUTPUT_DIR / "MULTI_AGENT"
MULTI_AGENT_DIR.mkdir(parents=True, exist_ok=True)


def _embed_img_base64(path_str):
    p = Path(path_str)
    if not p.exists():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def generate_reports(report):
    """
    Write:
      - outputs/MULTI_AGENT/MULTI_AGENT_REPORT.json
      - outputs/MULTI_AGENT/MULTI_AGENT_REPORT.md
      - outputs/MULTI_AGENT/EXECUTIVE_REPORT.html (with embedded PNG maps)
    """
    json_path = MULTI_AGENT_DIR / "MULTI_AGENT_REPORT.json"
    md_path = MULTI_AGENT_DIR / "MULTI_AGENT_REPORT.md"
    html_path = MULTI_AGENT_DIR / "EXECUTIVE_REPORT.html"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, default=str)

    # Markdown report
    md_lines = [
        "# GeoSpatial Agentic AI — Executive Analysis Report",
        "",
        f"- **Goal:** {report['goal']}",
        f"- **Status:** `{report['status']}`  |  **Run ID:** `{report.get('run_id', '—')}`",
        f"- **Timestamp:** {report['timestamp']}",
        f"- **Total Duration:** {report['total_duration_s']} s",
        f"- **Data Source:** `{report['plan']['data_source']}`",
    ]
    critic = report.get("critic")
    if critic:
        md_lines.append(
            f"- **Critic Verdict:** `{critic['verdict']}` (confidence `{critic['confidence']:.0%}`)"
        )
    integ = report.get("integrity_report")
    if integ:
        md_lines.append(
            f"- **GeoIntegrity Score ($S$):** `{integ['integrity_score']:.3f}` | "
            f"**Decision:** `{integ['decision']}`"
            + (" *(CRITICAL OVERRIDE)*" if integ.get("critical_override_triggered") else "")
        )
    md_lines.extend([
        "",
        "## 1. Planning Agent Rationale",
        report["plan"].get("rationale", ""),
        "",
        "## 2. Multi-Agent Execution Trace",
        "| Step | Agent | Tool | Status | Duration (s) | Summary |",
        "|---:|---|---|---|---:|---|",
    ])
    for entry in report.get("trace", []):
        md_lines.append(
            f"| {entry['step']} | `{entry['agent']}` | `{entry['tool']}` | "
            f"{entry['status']} | {entry['duration_s']} | {entry['summary']} |"
        )

    if critic and critic.get("checks"):
        md_lines.extend([
            "",
            "## 3. Critic & Verification Checks",
            "| Check | Status | Detail |",
            "|---|---|---|",
        ])
        for chk in critic["checks"]:
            md_lines.append(f"| {chk['check']} | **{chk['status']}** | {chk['detail']} |")

    if integ:
        md_lines.extend([
            "",
            "## 3b. GeoIntegrity Scientific Integrity Engine",
            f"- **Integrity Score ($S$):** `{integ['integrity_score']:.3f}`  |  "
            f"**Decision:** `{integ['decision']}`  |  "
            f"**Cross-Layer Checks:** `{integ['cross_layer_checks_run']}`",
            f"- **Optimal Recovery:** `{integ['recovery_plan']['optimal_action']}` — {integ['recovery_plan']['rationale']}",
            "",
            "| Dimension | Score ($C_i$) | Weight ($w_i$) |",
            "|---|---:|---:|",
        ])
        for dim, sc in integ.get("dimension_scores", {}).items():
            wt = integ.get("dimension_weights", {}).get(dim, 0.0)
            md_lines.append(f"| `{dim}` | `{sc:.2f}` | `{wt:.2f}` |")
        ep = integ.get("error_propagation", {})
        if ep.get("root_causes"):
            md_lines.append(
                f"\n- **Error Propagation Trace:** roots=`{ep['root_causes']}`, "
                f"recompute_order=`{ep['recompute_order']}`"
            )

    prov = report.get("provenance")
    if prov:
        md_lines.extend([
            "",
            "## 3c. Scientific Provenance Manifest",
            f"- **Collections:** `{prov.get('datasets_and_collections')}`",
            f"- **CRS:** `{prov.get('crs_list')}`  |  **Scales (m):** `{prov.get('scales_meters')}`",
            f"- **SHA-256 Checksums Recorded:** `{len(prov.get('artifact_checksums_sha256', {}))}`",
        ])

    mem_deltas = report.get("memory_deltas") or []
    if mem_deltas:
        md_lines.extend([
            "",
            "## 4. Memory Agent — Comparison vs Previous Run",
            "| Metric | Previous | Current | Delta |",
            "|---|---:|---:|---:|",
        ])
        for d in mem_deltas:
            md_lines.append(f"| `{d['metric']}` | {d['previous']} | {d['current']} | {d['delta']:+} |")

    vr = report.get("visual_reasoning")
    if vr:
        md_lines.extend([
            "",
            f"## 5. Visual Reasoning Agent ({vr['mode']} · `{vr['model']}`)",
            "",
            vr.get("analysis_markdown", ""),
        ])

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Standalone printable HTML Executive Report with embedded maps
    trace_rows = "".join(
        f"<tr><td>{t['step']}</td><td><code>{html.escape(t['agent'])}</code></td>"
        f"<td><code>{html.escape(t['tool'])}</code></td><td><b>{html.escape(t['status'])}</b></td>"
        f"<td>{t['duration_s']}</td><td>{html.escape(str(t['summary']))}</td></tr>"
        for t in report.get("trace", [])
    )

    critic_html = ""
    if critic and critic.get("checks"):
        badge_col = "#10b981" if critic["verdict"] == "PASS" else ("#f59e0b" if critic["verdict"] == "WARN" else "#ef4444")
        c_rows = "".join(
            f"<tr><td>{html.escape(c['check'])}</td><td><b>{html.escape(c['status'])}</b></td>"
            f"<td>{html.escape(str(c['detail']))}</td></tr>"
            for c in critic["checks"]
        )
        critic_html = (
            f"<h2>Critic &amp; Verification "
            f"<span class='badge' style='background:{badge_col}'>{critic['verdict']} · {critic['confidence']:.0%}</span></h2>"
            f"<table><tr><th>Check</th><th>Status</th><th>Detail</th></tr>{c_rows}</table>"
        )

    integ_html = ""
    if integ:
        i_col = "#10b981" if integ["decision"] == "ACCEPT" else ("#f59e0b" if integ["decision"] == "REQUEST_EVIDENCE" else "#ef4444")
        d_rows = "".join(
            f"<tr><td><code>{html.escape(dim)}</code></td><td><b>{sc:.2f}</b></td><td>{integ.get('dimension_weights', {}).get(dim, 0.0):.2f}</td></tr>"
            for dim, sc in integ.get("dimension_scores", {}).items()
        )
        override_note = " <span class='badge' style='background:#ef4444'>CRITICAL OVERRIDE</span>" if integ.get("critical_override_triggered") else ""
        rec_plan = integ.get("recovery_plan", {})
        integ_html = (
            f"<h2>GeoIntegrity Scientific Integrity Engine "
            f"<span class='badge' style='background:{i_col}'>S={integ['integrity_score']:.3f} · {html.escape(integ['decision'])}</span>"
            f"{override_note}</h2>"
            f"<table><tr><th>Dimension</th><th>Score (C<sub>i</sub>)</th><th>Weight (w<sub>i</sub>)</th></tr>{d_rows}</table>"
            f"<div class='panel' style='margin-top:10px;'><b>Optimal Recovery Action:</b> "
            f"<code>{html.escape(str(rec_plan.get('optimal_action', '—')))}</code> — "
            f"{html.escape(str(rec_plan.get('rationale', '')))}</div>"
        )

    img_blocks = []
    for item in report.get("generated_images", [])[:4]:
        uri = _embed_img_base64(item["path"])
        if uri:
            img_blocks.append(
                f"<div class='img-card'><img src='{uri}'/>"
                f"<div class='cap'>{html.escape(item['label'])}</div></div>"
            )
    gallery_html = f"<h2>Generated Maps</h2><div class='gallery'>{''.join(img_blocks)}</div>" if img_blocks else ""

    vr_html = ""
    if vr:
        safe_vr = html.escape(vr.get("analysis_markdown", "")).replace("\n", "<br>")
        vr_html = (
            f"<h2>Visual Reasoning ({html.escape(vr['mode'])} · {html.escape(vr['model'])})</h2>"
            f"<div class='panel'>{safe_vr}</div>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>GeoSpatial Agentic AI — Executive Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  .header {{ background: linear-gradient(135deg, #0b1120, #064e3b); color: #f8fafc; padding: 28px 36px; }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .header p {{ margin: 0; color: #a7f3d0; font-size: 14px; }}
  .container {{ max-width: 1080px; margin: 24px auto; padding: 0 24px 40px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-left: 4px solid #10b981; border-radius: 10px; padding: 14px; }}
  .kpi .lbl {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: .06em; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  h2 {{ font-size: 17px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; margin-top: 26px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,.06); font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #0f172a; color: #f8fafc; font-weight: 600; }}
  .badge {{ color: #fff; padding: 3px 10px; border-radius: 999px; font-size: 12px; margin-left: 8px; }}
  .gallery {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }}
  .img-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; }}
  .img-card img {{ width: 100%; border-radius: 6px; }}
  .cap {{ font-size: 12px; color: #475569; margin-top: 6px; font-weight: 600; }}
  .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; line-height: 1.55; font-size: 13px; }}
</style></head><body>
<div class="header">
  <h1>GeoSpatial Agentic AI — Executive Report</h1>
  <p>{html.escape(report['goal'])}</p>
</div>
<div class="container">
  <div class="kpis">
    <div class="kpi"><div class="lbl">Status</div><div class="val">{html.escape(report['status'])}</div></div>
    <div class="kpi"><div class="lbl">Duration</div><div class="val">{report['total_duration_s']} s</div></div>
    <div class="kpi"><div class="lbl">Source</div><div class="val">{html.escape(report['plan']['data_source'])}</div></div>
    <div class="kpi"><div class="lbl">Critic Score</div><div class="val">{html.escape(critic['verdict']) if critic else '—'} ({f"{critic['confidence']:.0%}" if critic else '—'})</div></div>
  </div>
  <h2>Planning Rationale</h2>
  <div class="panel">{html.escape(report['plan'].get('rationale', ''))}</div>
  <h2>Multi-Agent Execution Trace</h2>
  <table><tr><th>#</th><th>Agent</th><th>Tool</th><th>Status</th><th>Time (s)</th><th>Summary</th></tr>{trace_rows}</table>
  {critic_html}
  {integ_html}
  {gallery_html}
  {vr_html}
</div></body></html>"""

    html_path.write_text(doc_html, encoding="utf-8")
    return json_path, md_path, html_path
