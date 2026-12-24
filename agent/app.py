
from datetime import date, timedelta
from pathlib import Path
import json
import re
import sys

import streamlit as st
import ollama

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent import (
    climate_terrain_agent,
    critic_agent,
    decision_agent,
    fastsam_agent,
    foundation_model_agent,
    geoagent,
    gee_agent,
    global_aoi,
    index_change_agent,
    lulc_agent,
    memory_agent,
    multi_agent,
    ndvi_analyzer,
    network_agent,
    planning_agent,
    poi_agent,
    report_agent,
    sar_agent,
    spectral_indices,
    vector_agent,
    visual_reasoning_agent,
    workflow_executor,
)


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = DATA_DIR / "vectors"
OUTPUT_DIR = BASE_DIR / "outputs"
CONFIG_FILE = AGENT_DIR / "band_config.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "qwen3:4b"

workflow_executor.MODEL_NAME = MODEL_NAME

st.set_page_config(
    page_title="GeoSpatial AI",
    page_icon="G",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# GLOBAL UI / UX STYLING
# ==========================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* Clean light canvas with subtle ambient tint */
    .stApp {
        background:
            radial-gradient(ellipse 80% 45% at 50% -8%, rgba(13, 148, 136, 0.07), transparent),
            radial-gradient(circle at 90% 20%, rgba(59, 130, 246, 0.05), transparent 40%),
            #f8fafc;
        color: #0f172a;
    }

    /* Main container */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
        font-weight: 600 !important;
        color: #0f172a !important;
    }

    /* Light frosted-glass executive header */
    .geo-hero {
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.05);
    }
    .geo-hero-kicker {
        color: #0f766e;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .geo-hero h1 {
        color: #0f172a;
        font-size: 1.65rem;
        font-weight: 650;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .geo-hero p {
        color: #475569;
        font-size: 0.9rem;
        margin: 0 0 0.9rem 0;
        max-width: 720px;
        line-height: 1.5;
    }

    /* Minimal status pills */
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.24rem 0.65rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 500;
        background: rgba(241, 245, 249, 0.9);
        border: 1px solid rgba(15, 23, 42, 0.09);
        color: #334155;
    }
    .pill-ok {
        border-color: rgba(13, 148, 136, 0.28);
        color: #0f766e;
        background: rgba(204, 251, 241, 0.55);
    }
    .pill-warn {
        border-color: rgba(217, 119, 6, 0.28);
        color: #b45309;
        background: rgba(254, 243, 199, 0.7);
    }

    /* Light glass KPI metric cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.76);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(15, 23, 42, 0.18);
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.07);
    }
    div[data-testid="stMetric"] label {
        color: #64748b !important;
        font-size: 0.74rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.55rem !important;
        font-weight: 650 !important;
        font-variant-numeric: tabular-nums;
    }

    /* Capability cards */
    .wf-card {
        background: rgba(255, 255, 255, 0.72);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.75rem;
        min-height: 92px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        transition: border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease;
    }
    .wf-card:hover {
        border-color: rgba(15, 23, 42, 0.16);
        background: rgba(255, 255, 255, 0.94);
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }
    .wf-card-title {
        color: #0f172a;
        font-size: 0.9rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .wf-card-desc {
        color: #475569;
        font-size: 0.81rem;
        line-height: 1.45;
    }

    /* File row card */
    .file-card {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.4rem;
    }
    .file-card-name {
        color: #0f172a;
        font-size: 0.85rem;
        font-weight: 500;
        word-break: break-all;
    }
    .file-card-meta {
        color: #64748b;
        font-size: 0.75rem;
    }

    /* Expanders, tabs & chat */
    div[data-testid="stExpander"], div[data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.74) !important;
        backdrop-filter: blur(12px);
        border: 1px solid rgba(15, 23, 42, 0.08) !important;
        border-radius: 12px !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: rgba(241, 245, 249, 0.85);
        padding: 0.25rem;
        border-radius: 10px;
        border: 1px solid rgba(15, 23, 42, 0.07);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 0.38rem 0.85rem;
        font-size: 0.84rem;
    }

    /* Crisp light SaaS buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 500;
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid rgba(15, 23, 42, 0.12);
        color: #0f172a;
        transition: all 0.14s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #ffffff;
        border-color: rgba(15, 23, 42, 0.28);
    }
    .stButton > button[kind="primary"] {
        background: #0f172a;
        border: 1px solid #0f172a;
        color: #f8fafc;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background: #1e293b;
        border-color: #1e293b;
    }

    /* Light frosted sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(248, 250, 252, 0.86) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }
    .sidebar-brand {
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .sidebar-brand-title {
        color: #0f172a;
        font-size: 1.02rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .sidebar-brand-sub {
        color: #64748b;
        font-size: 0.72rem;
        font-weight: 500;
        margin-top: 0.15rem;
    }
    .sidebar-stat {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.76rem;
        color: #475569;
        padding: 0.28rem 0;
        border-bottom: 1px solid rgba(15, 23, 42, 0.06);
    }
    .dot-ok { color: #0f766e; font-weight: 600; }
    .dot-off { color: #b45309; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def load_json(path):

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except Exception:
        return None


def save_uploaded_files(files):

    saved = []

    for file in files:

        if not file.name.lower().endswith((".tif", ".tiff")):
            continue

        destination = DATA_DIR / Path(file.name).name

        destination.write_bytes(file.getvalue())

        saved.append(destination.name)

    return saved


def save_uploaded_vectors(files):

    allowed_exts = (
        ".shp", ".dbf", ".shx", ".prj", ".cpg", ".sbn", ".sbx",
        ".geojson", ".json", ".gpkg", ".kml", ".zip"
    )
    saved = []

    for file in files:
        if not file.name.lower().endswith(allowed_exts):
            continue
        destination = VECTOR_DIR / Path(file.name).name
        destination.write_bytes(file.getvalue())
        saved.append(destination.name)

    return saved


def get_raster_files():

    return sorted(
        list(DATA_DIR.glob("*.tif"))
        + list(DATA_DIR.glob("*.tiff"))
    )


def is_ndvi_action_request(prompt):
    text = prompt.lower().strip()
    if "ndvi" not in text:
        return False
    # Do not trigger execution on pure explanation questions
    if re.search(r"^\s*(what is|explain|define|why is|tell me about)\b", text):
        if not re.search(r"\b(do|run|calculate|compute|perform|generate|create|make|analyze|analyse)\b", text):
            return False
    return bool(
        re.search(
            r"\b(do|run|calculate|compute|perform|generate|create|make|start|execute|show|analyze|analyse|analysis)\b",
            text,
        )
        or text == "ndvi"
    )


def is_vector_action_request(prompt):
    text = prompt.lower().strip()
    vector_terms = ("vector", "shapefile", "geojson", "gpkg", "kml", "aoi", "clip")
    if not any(term in text for term in vector_terms):
        return False
    if re.search(r"^\s*(what is|explain|define|why is|tell me about)\b", text):
        if not re.search(r"\b(do|run|check|calculate|compute|clip|export|analyze|analyse|reproject)\b", text):
            return False
    return bool(
        re.search(
            r"\b(do|run|check|calculate|compute|clip|cling|export|analyze|analyse|analysis|reproject|area|projection|crs)\b",
            text,
        )
    )


def is_spectral_index_action_request(prompt):
    text = prompt.lower().strip()
    indices_found, wants_all = spectral_indices.extract_indices_from_prompt(text)
    if not indices_found:
        return False
    # Exclude pure NDVI-only requests (handled by the dedicated fast NDVI path unless user asks for multiple/all)
    if not wants_all and indices_found == ["NDVI"]:
        return False
    if re.search(r"^\s*(what is|explain|define|why is|tell me about)\b", text):
        if not re.search(r"\b(do|run|calculate|compute|perform|generate|create|make|analyze|analyse|clip)\b", text):
            return False
    return bool(
        re.search(
            r"\b(do|run|calculate|compute|perform|generate|create|make|start|execute|show|analyze|analyse|analysis|clip|for|of|od|in)\b",
            text,
        )
        or wants_all
        or len(indices_found) >= 1
    )


def get_raster_band_count(path):
    try:
        import rasterio
        with rasterio.open(path) as src:
            return src.count
    except Exception:
        return None


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="sidebar-brand-title">GeoSpatial AI</div>
    <div class="sidebar-brand-sub">Spatial Intelligence Platform</div>
</div>
""", unsafe_allow_html=True)

WORKSPACE_GROUPS = {
    "Core Workspace": [
        "Dashboard",
        "AI Chat",
        "Multi-Agent Studio",
        "FastSAM-s Digitizer",
        "Decision Intelligence",
    ],
    "Earth Observation": [
        "NDVI Analysis",
        "Spectral Indices",
        "Dynamic World LULC",
        "Foundation Models (GFM)",
        "GEE Satellite Download",
    ],
    "Spatial & Network": [
        "Vector Analysis & AOI Clip",
        "Network Analysis",
    ],
    "Data & Reports": [
        "Satellite Data Upload",
        "Data Inspection",
        "Quality Assessment",
        "Band Identification",
        "Image Preprocessing",
        "Workflow Execution",
        "Results and Reports",
    ],
}

NAV_LABELS = {
    "Dashboard": "Overview",
    "AI Chat": "AI Assistant",
    "Multi-Agent Studio": "Multi-Agent Studio",
    "FastSAM-s Digitizer": "FastSAM-s Digitizer",
    "Decision Intelligence": "Decision Intelligence",
    "Satellite Data Upload": "Data Upload",
    "Data Inspection": "Data Inspection",
    "Quality Assessment": "Quality Assurance",
    "Band Identification": "Band Mapping",
    "Image Preprocessing": "Preprocessing",
    "NDVI Analysis": "NDVI Analysis",
    "Spectral Indices": "Spectral Indices",
    "Dynamic World LULC": "Dynamic World LULC",
    "Foundation Models (GFM)": "Foundation Models",
    "Vector Analysis & AOI Clip": "Vector & AOI Clip",
    "Network Analysis": "Network Routing",
    "GEE Satellite Download": "Earth Engine Download",
    "Workflow Execution": "Workflow Runner",
    "Results and Reports": "Outputs & Reports",
}

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"

def _group_for(p):
    for g, items in WORKSPACE_GROUPS.items():
        if p in items:
            return g
    return "Core Workspace"

selected_group = st.sidebar.selectbox(
    "Workspace",
    list(WORKSPACE_GROUPS.keys()),
    index=list(WORKSPACE_GROUPS.keys()).index(_group_for(st.session_state["nav_page"])),
)
group_pages = WORKSPACE_GROUPS[selected_group]
default_idx = group_pages.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in group_pages else 0

page = st.sidebar.radio(
    "Navigation",
    group_pages,
    index=default_idx,
    format_func=lambda key: NAV_LABELS[key],
    label_visibility="collapsed"
)
st.session_state["nav_page"] = page

st.sidebar.divider()

_gee_cfg_sb = gee_agent.load_gee_config()
_gee_ready = bool(_gee_cfg_sb.get("project_id"))
_admin_shps_sb = vector_agent.find_admin_shapefiles()
_shps_ready = bool(_admin_shps_sb.get("district") or _admin_shps_sb.get("state"))
_local_tifs_sb = len(get_raster_files())

st.sidebar.markdown("**System Status**")
st.sidebar.markdown(
    f"""
    <div class="sidebar-stat"><span>Local GeoTIFFs</span><span class="{'dot-ok' if _local_tifs_sb else 'dot-off'}">{_local_tifs_sb} ready</span></div>
    <div class="sidebar-stat"><span>India Shapefiles</span><span class="{'dot-ok' if _shps_ready else 'dot-off'}">{'Loaded' if _shps_ready else 'Missing'}</span></div>
    <div class="sidebar-stat"><span>Earth Engine</span><span class="{'dot-ok' if _gee_ready else 'dot-off'}">{'Configured' if _gee_ready else 'Setup'}</span></div>
    <div class="sidebar-stat"><span>Ollama Model</span><span class="dot-ok">{MODEL_NAME}</span></div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()
st.sidebar.caption("Resourcesat-2 LISS-3 · Sentinel-2 · Landsat 8/9")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    files = get_raster_files()
    inspection = load_json(OUTPUT_DIR / "LISS3_INSPECTION.json")
    quality = load_json(OUTPUT_DIR / "LISS3_QUALITY_REPORT.json")
    ndvi_report = load_json(OUTPUT_DIR / "NDVI" / "NDVI_REPORT.json")

    gee_ok = bool(gee_agent.load_gee_config().get("project_id"))
    all_outputs = [p for p in OUTPUT_DIR.rglob("*") if p.is_file()]

    passed_qa = (
        sum(1 for x in quality.get("quality_results", []) if x.get("status") == "PASS")
        if quality else 0
    )
    total_qa = len(quality.get("quality_results", [])) if quality else 0

    st.markdown(
        f"""
        <div class="geo-hero">
            <div class="geo-hero-kicker">Geospatial Intelligence Platform</div>
            <h1>GeoSpatial AI</h1>
            <p>
                Unified multi-agent remote sensing, FastSAM-s GPU digitization, spatial decision
                intelligence, and Earth Engine workflows.
            </p>
            <div class="pill-row">
                <span class="status-pill pill-ok">{len(files)} Local GeoTIFFs</span>
                <span class="status-pill {'pill-ok' if gee_ok else 'pill-warn'}">Earth Engine: {'Connected' if gee_ok else 'Not Configured'}</span>
                <span class="status-pill pill-ok">9 Spectral Indices</span>
                <span class="status-pill pill-ok">India & Global AOIs</span>
                <span class="status-pill">Model: {MODEL_NAME}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Local GeoTIFFs", len(files))
    col2.metric(
        "Quality Pass Rate",
        f"{passed_qa}/{total_qa}" if total_qa else "—"
    )
    col3.metric(
        "Scene Mean NDVI",
        f"{ndvi_report['statistics']['mean']:.3f}" if ndvi_report else "—"
    )
    col4.metric("Generated Outputs", len(all_outputs))

    # Quick-Launch Bar
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("Open AI Assistant", type="primary", use_container_width=True):
        st.session_state["nav_page"] = "AI Chat"
        st.rerun()
    if q2.button("FastSAM-s Digitizer", use_container_width=True):
        st.session_state["nav_page"] = "FastSAM-s Digitizer"
        st.rerun()
    if q3.button("Decision Intelligence", use_container_width=True):
        st.session_state["nav_page"] = "Decision Intelligence"
        st.rerun()
    if q4.button("Multi-Agent Studio", use_container_width=True):
        st.session_state["nav_page"] = "Multi-Agent Studio"
        st.rerun()

    # Latest visual outputs gallery
    gallery_items = []
    fcc_png = OUTPUT_DIR / "PREPROCESSED" / "LISS3_FALSE_COLOUR.png"
    ndvi_png = OUTPUT_DIR / "NDVI" / "LISS3_NDVI.png"
    if fcc_png.exists():
        gallery_items.append(("LISS-3 False Colour Composite", fcc_png))
    if ndvi_png.exists():
        gallery_items.append(("Full-Scene NDVI Map", ndvi_png))
    clipped_ndvis = sorted(
        (OUTPUT_DIR / "NDVI").glob("CLIPPED_*_NDVI.png"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    ) if (OUTPUT_DIR / "NDVI").exists() else []
    if clipped_ndvis:
        label = clipped_ndvis[0].stem.replace("CLIPPED_", "").replace("_NDVI", "").replace("_", " ").title()
        gallery_items.append((f"Latest AOI NDVI: {label}", clipped_ndvis[0]))

    if gallery_items:
        st.subheader("Latest Visual Products")
        gcols = st.columns(len(gallery_items))
        for col, (caption, img_path) in zip(gcols, gallery_items):
            with col:
                st.image(str(img_path), caption=caption, width="stretch")

    st.divider()
    st.subheader("Platform Capabilities")

    capabilities = [
        ("Multi-Agent Orchestration", "Planning Agent, Geospatial Agent, Critic Agent, and Visual Reasoning with SHA-256 provenance."),
        ("Spectral Indices & LULC", "NDVI, EVI, SAVI, NDWI, MNDWI, NDBI, NBR, MSI, NDSI, and Dynamic World 10m land cover."),
        ("FastSAM-s GPU Digitizer", "Extract georeferenced GeoJSON/GeoPackage polygons from satellite basemaps or GeoTIFFs on CUDA."),
        ("Spatial Decision Intelligence", "5-domain MCDA engine with hard exclusions and ±15% sensitivity robustness checks."),
        ("Google Earth Engine & SAR", "Cloud-filtered Sentinel-2 SR, Landsat 8/9, Sentinel-1 SAR flood mapping, and SRTM/CHIRPS/ERA5."),
        ("Vector & Network Analysis", "789 Indian districts, 40 states, global AOI fallback, and OSM/OSRM routing."),
    ]

    c_cols = st.columns(3)
    for i, (title, desc) in enumerate(capabilities):
        with c_cols[i % 3]:
            st.markdown(
                f"""
                <div class="wf-card">
                    <div class="wf-card-title">{title}</div>
                    <div class="wf-card-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================================
# MULTI-AGENT STUDIO
# ==========================================

elif page == "Multi-Agent Studio":

    st.title("🤝 7-Agent Agentic AI Studio")
    st.caption(
        "Closed-loop autonomous platform: **Memory** → **Planning** → **Geospatial** → "
        "**Climate & Terrain** → **Critic & Verifier** → **Visual Reasoning (`qwen3.5:4b`)** → **Report Synthesis**."
    )

    # 7-agent architecture overview (two clean rows)
    ac1, ac2, ac3, ac4 = st.columns(4)
    for col, title, desc in [
        (ac1, "💾 1. Memory Agent", "SQLite run history, recalls previous AOI runs & computes metric deltas."),
        (ac2, "🧠 2. Planning Agent", f"Checks AOIs, bands & GEE; builds validated JSON plans ({planning_agent.PLANNER_MODEL})."),
        (ac3, "🛰️ 3. Geospatial Agent", "LISS-3 QA, vectors, 6-band GEE, 9 indices, LULC & OSM routing."),
        (ac4, "🌦️ 4. Climate & Terrain", "SRTM 30m DEM, CHIRPS rainfall & ERA5-Land temperature via GEE."),
    ]:
        with col:
            st.markdown(f'<div class="wf-card"><div class="wf-card-title">{title}</div><div class="wf-card-desc">{desc}</div></div>', unsafe_allow_html=True)

    bc_a1, bc_a2, bc_a3 = st.columns(3)
    for col, title, desc in [
        (bc_a1, "🛡️ 5. Critic & Verifier", "Programmatic QA checks (bounds, Water=0, area) + auto-retry loop."),
        (bc_a2, "👁️ 6. Visual Reasoning", f"Inspects rendered map PNGs with local vision LLM ({visual_reasoning_agent.VISION_MODEL})."),
        (bc_a3, "📄 7. Report Synthesis", "Compiles JSON, Markdown & printable HTML executive brief with embedded maps."),
    ]:
        with col:
            st.markdown(f'<div class="wf-card"><div class="wf-card-title">{title}</div><div class="wf-card-desc">{desc}</div></div>', unsafe_allow_html=True)

    st.divider()

    # Quick example goals
    st.markdown("**Example Multi-Agent Goals:**")
    eg1, eg2, eg3, eg4 = st.columns(4)
    if eg1.button("🌿 NDVI + Visual Check: Medak", width="stretch"):
        st.session_state.ma_goal_input = "Compute NDVI of Medak and visually inspect the map."
    if eg2.button("🌍 GEE NDVI + Vision: Adilabad", width="stretch"):
        st.session_state.ma_goal_input = "Download and compute NDVI of Adilabad and interpret the spatial patterns visually."
    if eg3.button("🗺️ Dynamic World LULC: Adilabad", width="stretch"):
        st.session_state.ma_goal_input = "Get Dynamic World LULC stats of Adilabad and visually inspect the map."
    if eg4.button("🌦️ DEM + Rain + Temp: Adilabad", width="stretch"):
        st.session_state.ma_goal_input = "Analyze SRTM elevation, CHIRPS rainfall and ERA5 temperature of Adilabad."

    goal_text = st.text_area(
        "Describe your geospatial analysis goal",
        value=st.session_state.get("ma_goal_input", ""),
        placeholder="e.g., Compute NDVI and NDWI for Medak district and visually explain vegetation vs water bodies.",
        height=95,
        key="ma_goal_box",
    )

    bc1, bc2 = st.columns(2)
    plan_btn = bc1.button("🧠 Step 1: Generate Plan Only", width="stretch")
    run_btn = bc2.button("🚀 Run Full 3-Agent Pipeline", type="primary", width="stretch")

    if plan_btn:
        if not goal_text.strip():
            st.warning("Enter a geospatial goal first.")
        else:
            with st.spinner("Planning Agent is analyzing your goal and checking data availability..."):
                try:
                    new_plan = planning_agent.create_plan(goal_text.strip(), use_llm_rationale=True)
                    st.session_state.ma_pending_plan = new_plan
                    st.success("Validated multi-agent plan created.")
                except Exception as err:
                    st.error(str(err))

    if run_btn:
        if not goal_text.strip():
            st.warning("Enter a geospatial goal first.")
        else:
            status_box = st.status("Running Multi-Agent Pipeline...", expanded=True)
            try:
                plan_to_run = st.session_state.get("ma_pending_plan")
                if not plan_to_run or plan_to_run.get("goal") != goal_text.strip():
                    status_box.write("🧠 **Planning Agent**: Building validated execution plan...")
                    plan_to_run = planning_agent.create_plan(goal_text.strip(), use_llm_rationale=True)
                    st.session_state.ma_pending_plan = plan_to_run

                def _on_progress(step, entry):
                    icon = "🛰️" if step["agent"] == "geospatial_agent" else "👁️"
                    if entry is None:
                        status_box.write(f"{icon} **{step['agent']}** → `{step['tool']}` ...")
                    else:
                        badge = "✅" if entry["status"] == "SUCCESS" else "❌"
                        status_box.write(
                            f"{badge} **{entry['agent']}** · `{entry['tool']}` "
                            f"({entry['duration_s']}s): {entry['summary']}"
                        )

                result = multi_agent.run_multi_agent(
                    goal_text.strip(),
                    plan=plan_to_run,
                    progress_callback=_on_progress,
                )
                st.session_state.ma_last_report = result
                st.session_state.pop("ma_pending_plan", None)

                if result["status"] == "SUCCESS":
                    status_box.update(
                        label=f"Multi-Agent Pipeline completed in {result['total_duration_s']}s",
                        state="complete",
                        expanded=False,
                    )
                else:
                    status_box.update(label="Multi-Agent Pipeline failed", state="error", expanded=True)
                    st.error(result.get("error", "Unknown error"))
            except Exception as err:
                status_box.update(label="Pipeline error", state="error", expanded=True)
                st.error(str(err))

    # Pending plan review card
    pending_plan = st.session_state.get("ma_pending_plan")
    if pending_plan:
        st.divider()
        st.subheader("🧠 Proposed Multi-Agent Plan")
        st.info(pending_plan.get("rationale", ""))
        for w in pending_plan.get("warnings", []):
            st.warning(w)
        import pandas as pd
        st.dataframe(
            pd.DataFrame([
                {
                    "Step": s["step"],
                    "Agent": s["agent"],
                    "Tool": s["tool"],
                    "Purpose": s["purpose"],
                }
                for s in pending_plan["steps"]
            ]),
            width="stretch",
            hide_index=True,
        )
        if st.button("✅ Approve & Execute This Plan", type="primary", key="ma_approve_btn"):
            with st.spinner("Executing approved multi-agent plan..."):
                result = multi_agent.run_multi_agent(
                    pending_plan["goal"],
                    plan=pending_plan,
                )
                st.session_state.ma_last_report = result
                st.session_state.pop("ma_pending_plan", None)
                st.rerun()

    # Last completed report display
    last_rep = st.session_state.get("ma_last_report") or load_json(
        OUTPUT_DIR / "MULTI_AGENT" / "MULTI_AGENT_REPORT.json"
    )
    if last_rep:
        st.divider()
        st.subheader("Latest Multi-Agent Run")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", last_rep["status"])
        m2.metric("Duration", f"{last_rep['total_duration_s']} s")
        m3.metric("Data Source", "GEE S2" if last_rep["plan"]["data_source"] == "gee_sentinel2" else "Local LISS-3")
        m4.metric("Steps Executed", len(last_rep.get("trace", [])))

        st.caption(f"**Goal:** {last_rep['goal']}  ·  **Rationale:** {last_rep['plan'].get('rationale', '')}")

        import pandas as pd
        st.markdown("#### Execution Trace")
        st.dataframe(
            pd.DataFrame([
                {
                    "Step": t["step"],
                    "Agent": t["agent"],
                    "Tool": t["tool"],
                    "Status": t["status"],
                    "Duration (s)": t["duration_s"],
                    "Summary": t["summary"],
                }
                for t in last_rep.get("trace", [])
            ]),
            width="stretch",
            hide_index=True,
        )

        # Critic & Verification panel
        critic_info = last_rep.get("critic")
        if critic_info and critic_info.get("checks"):
            st.markdown(
                f"#### 🛡️ Critic & Verification Agent — "
                f"`{critic_info['verdict']}` (Confidence: **{critic_info['confidence']:.0%}**)"
            )
            st.dataframe(pd.DataFrame(critic_info["checks"]), width="stretch", hide_index=True)

        # GeoIntegrity Scientific Integrity Engine panel
        integ_info = last_rep.get("integrity_report")
        if integ_info:
            st.markdown(
                f"#### 🔬 GeoIntegrity Scientific Integrity Engine — "
                f"`{integ_info['decision']}`"
                + (" *(CRITICAL OVERRIDE)*" if integ_info.get("critical_override_triggered") else "")
            )
            gi1, gi2, gi3, gi4 = st.columns(4)
            gi1.metric("Integrity Score (S)", f"{integ_info['integrity_score']:.3f}")
            gi2.metric("Decision Gate", integ_info["decision"])
            gi3.metric("Cross-Layer Checks", str(integ_info.get("cross_layer_checks_run", 0)))
            gi4.metric("Faults Detected", str(len(integ_info.get("fault_codes", []))))

            dim_df = pd.DataFrame([
                {"Dimension": k, "Score": v, "Weight": integ_info.get("dimension_weights", {}).get(k, 0.0)}
                for k, v in integ_info.get("dimension_scores", {}).items()
            ])
            st.bar_chart(dim_df.set_index("Dimension")["Score"], height=220)

            rec_plan = integ_info.get("recovery_plan", {})
            st.caption(
                f"**Recovery Optimizer:** `{rec_plan.get('optimal_action', '—')}` — {rec_plan.get('rationale', '')}"
            )
            with st.expander("View Cross-Layer Findings, Error Propagation DAG & Provenance", expanded=False):
                if integ_info.get("findings"):
                    st.dataframe(pd.DataFrame(integ_info["findings"]), width="stretch", hide_index=True)
                ep_info = integ_info.get("error_propagation", {})
                if ep_info.get("root_causes"):
                    st.json(ep_info)
                if last_rep.get("provenance"):
                    st.json(last_rep["provenance"])

        # Memory Agent deltas
        mem_deltas = last_rep.get("memory_deltas") or []
        if mem_deltas:
            st.markdown("#### 💾 Memory Agent — Change vs Previous Run")
            st.dataframe(pd.DataFrame(mem_deltas), width="stretch", hide_index=True)

        # Visual Reasoning Agent output panel
        vr = last_rep.get("visual_reasoning")
        if vr:
            st.markdown(
                f"#### 👁️ Visual Reasoning Agent Report "
                f"(`{vr['mode']}` · `{vr['model']}`)"
            )
            inspected = [p for p in vr.get("inspected_images", []) if Path(p).exists()]
            if inspected:
                v_cols = st.columns([1.05, 1.35])
                with v_cols[0]:
                    labels = vr.get("inspected_labels", [])
                    for idx_img, img_p in enumerate(inspected):
                        cap = labels[idx_img] if idx_img < len(labels) else Path(img_p).name
                        st.image(img_p, caption=cap, width="stretch")
                with v_cols[1]:
                    st.markdown(vr.get("analysis_markdown", ""))
            else:
                st.markdown(vr.get("analysis_markdown", ""))

        # Download buttons
        d1, d2, d3 = st.columns(3)
        rep_json = OUTPUT_DIR / "MULTI_AGENT" / "MULTI_AGENT_REPORT.json"
        rep_md = OUTPUT_DIR / "MULTI_AGENT" / "MULTI_AGENT_REPORT.md"
        rep_html = OUTPUT_DIR / "MULTI_AGENT" / "EXECUTIVE_REPORT.html"
        if rep_json.exists():
            d1.download_button(
                "Download JSON Report",
                data=rep_json.read_bytes(),
                file_name=rep_json.name,
                key="ma_dl_json",
                width="stretch",
            )
        if rep_md.exists():
            d2.download_button(
                "Download Markdown Report",
                data=rep_md.read_bytes(),
                file_name=rep_md.name,
                key="ma_dl_md",
                width="stretch",
            )
        if rep_html.exists():
            d3.download_button(
                "Download HTML Executive Brief",
                data=rep_html.read_bytes(),
                file_name=rep_html.name,
                key="ma_dl_html",
                width="stretch",
            )

    # Persistent SQLite Run History
    recent_runs = memory_agent.list_recent_runs(limit=10)
    if recent_runs:
        import pandas as pd
        st.divider()
        st.subheader("💾 Memory Agent — Recent Runs")
        st.dataframe(pd.DataFrame(recent_runs), width="stretch", hide_index=True)


# ==========================================
# SATELLITE DATA UPLOAD
# ==========================================

elif page == "Satellite Data Upload":

    st.title("Satellite Data Upload")

    st.write(
        "Upload separate Resourcesat-2 LISS-3 "
        "GeoTIFF band files."
    )

    uploaded_files = st.file_uploader(
        "Select GeoTIFF files",
        type=["tif", "tiff"],
        accept_multiple_files=True
    )

    if st.button("Save Satellite Data"):

        if uploaded_files:

            saved = save_uploaded_files(uploaded_files)

            st.success(
                f"Saved {len(saved)} GeoTIFF files."
            )

            for name in saved:
                st.write("✓", name)

        else:

            st.warning("Select files first.")

    st.divider()

    st.subheader("Available Input Files")

    for file in get_raster_files():

        band_count = get_raster_band_count(file)
        band_info = f", {band_count} band(s)" if band_count else ""

        st.write(
            f"📄 {file.name} "
            f"({file.stat().st_size / 1024 / 1024:.2f} MB{band_info})"
        )

    st.info(
        "After uploading GeoTIFF files, you can run **NDVI Analysis** directly "
        "from the sidebar, ask **\"do NDVI\"** in **AI Chat**, or plan a "
        "pipeline in **Workflow Execution**."
    )


# ==========================================
# DATA INSPECTION
# ==========================================

elif page == "Data Inspection":

    st.title("Data Inspection")

    if st.button("Run Data Inspection"):

        with st.spinner("Inspecting satellite data..."):

            try:

                from agent.data_inspector import main

                main()

                st.success("Inspection completed.")

            except Exception as error:

                st.error(str(error))

    report = OUTPUT_DIR / "LISS3_INSPECTION.csv"

    if report.exists():

        st.subheader("Inspection Results")

        import pandas as pd

        df = pd.read_csv(report)

        st.dataframe(df, width="stretch")

        st.download_button(
            "Download Inspection CSV",
            report.read_bytes(),
            file_name=report.name
        )


# ==========================================
# QUALITY ASSESSMENT
# ==========================================

elif page == "Quality Assessment":

    st.title("Satellite Data Quality Assessment")

    if st.button("Run Quality Assessment"):

        with st.spinner("Assessing raster quality..."):

            try:

                from agent.quality_assessor import main

                main()

                st.success("Quality assessment completed.")

            except Exception as error:

                st.error(str(error))

    report = load_json(
        OUTPUT_DIR / "LISS3_QUALITY_REPORT.json"
    )

    if report:

        import pandas as pd

        df = pd.DataFrame(
            report["quality_results"]
        )

        st.subheader("Quality Report")

        st.dataframe(df, width="stretch")

        passed = sum(
            x["status"] == "PASS"
            for x in report["quality_results"]
        )

        review = sum(
            x["status"] == "REVIEW"
            for x in report["quality_results"]
        )

        errors = sum(
            x["status"] == "ERROR"
            for x in report["quality_results"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Passed", passed)
        c2.metric("Review", review)
        c3.metric("Errors", errors)


# ==========================================
# BAND IDENTIFICATION
# ==========================================

elif page == "Band Identification":

    st.title("LISS-3 Band Identification")

    if st.button("Identify Spectral Bands"):

        with st.spinner("Identifying bands..."):

            try:

                from agent.band_identifier import main

                main()

                st.success("Band inventory generated.")

            except Exception as error:

                st.error(str(error))

    report = load_json(
        OUTPUT_DIR / "LISS3_BAND_INVENTORY.json"
    )

    if report:

        import pandas as pd

        df = pd.DataFrame(
            report["identified_bands"]
        )

        st.dataframe(df, width="stretch")

        st.warning(
            "Band matches are provisional. "
            "Verify them against original product metadata."
        )


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

elif page == "Image Preprocessing":

    st.title("Image Preprocessing")

    files = get_raster_files()

    if len(files) < 4:

        st.warning(
            "Four separate single-band GeoTIFF files "
            "are required by the current preprocessing module."
        )

    else:

        st.write(
            "Map your actual input files to their "
            "verified spectral identities."
        )

        file_names = [f.name for f in files]

        current_config = load_json(
            CONFIG_FILE
        ) or {}

        mapping = {}

        for band in ["GREEN", "RED", "NIR", "SWIR"]:

            previous = current_config.get(band)

            index = (
                file_names.index(previous)
                if previous in file_names else 0
            )

            mapping[band] = st.selectbox(
                f"Select {band} band",
                file_names,
                index=index,
                key=f"mapping_{band}"
            )

        if len(set(mapping.values())) != 4:

            st.error(
                "Each spectral band must use a different file."
            )

        elif st.button("Save Band Mapping"):

            with open(
                CONFIG_FILE,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(mapping, f, indent=4)

            st.success("Band configuration saved.")

        st.caption(
            "Only use this mapping after verifying "
            "the spectral identity of each file."
        )

    if st.button("Run Preprocessing"):

        try:

            from agent.preprocessor import main

            with st.spinner("Processing satellite imagery..."):

                main()

            st.success("Preprocessing module finished.")

        except Exception as error:

            st.error(str(error))

    preview = (
        OUTPUT_DIR
        / "PREPROCESSED"
        / "LISS3_FALSE_COLOUR.png"
    )

    if preview.exists():

        st.subheader("False Colour Composite")

        st.image(
            str(preview),
            width="stretch"
        )


# ==========================================
# NDVI ANALYSIS
# ==========================================

elif page == "NDVI Analysis":

    st.title("NDVI Vegetation Analysis")

    st.write(
        "Compute Normalized Difference Vegetation Index "
        "`NDVI = (NIR - RED) / (NIR + RED)` from separate "
        "single-band GeoTIFFs or a multiband GeoTIFF."
    )

    files = get_raster_files()
    stack_candidate = (
        OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif"
    )

    multiband_candidates = []
    for f in files:
        cnt = get_raster_band_count(f)
        if cnt and cnt >= 2:
            multiband_candidates.append(f)
    if stack_candidate.exists():
        multiband_candidates.append(stack_candidate)

    input_mode = st.radio(
        "Input Mode",
        ["Separate single-band TIFFs", "Single multiband TIFF"],
        horizontal=True
    )

    run_kwargs = {}
    can_run = True

    if input_mode == "Separate single-band TIFFs":

        if len(files) < 2:
            st.warning(
                "Upload at least two GeoTIFF files (RED and NIR) "
                "on the Satellite Data Upload page."
            )
            can_run = False
        else:
            file_names = [f.name for f in files]
            current_config = load_json(CONFIG_FILE) or {}

            red_default = current_config.get("RED")
            nir_default = current_config.get("NIR")

            red_idx = (
                file_names.index(red_default)
                if red_default in file_names else 0
            )
            nir_idx = (
                file_names.index(nir_default)
                if nir_default in file_names
                else (1 if len(file_names) > 1 else 0)
            )

            c1, c2 = st.columns(2)
            selected_red = c1.selectbox(
                "Select RED band (e.g., B3 / BAND3)",
                file_names,
                index=red_idx,
                key="ndvi_red_file"
            )
            selected_nir = c2.selectbox(
                "Select NIR band (e.g., B4 / BAND4)",
                file_names,
                index=nir_idx,
                key="ndvi_nir_file"
            )

            if selected_red == selected_nir:
                st.error("RED and NIR must use different files.")
                can_run = False
            else:
                run_kwargs = {
                    "red_file": DATA_DIR / selected_red,
                    "nir_file": DATA_DIR / selected_nir,
                }

    else:

        if not multiband_candidates:
            st.warning(
                "No multiband GeoTIFF found. Upload one or run "
                "Image Preprocessing first."
            )
            can_run = False
        else:
            labels = [
                f"{p.name} ({'preprocessed' if p == stack_candidate else 'uploaded'})"
                for p in multiband_candidates
            ]
            chosen_label = st.selectbox(
                "Select multiband GeoTIFF",
                labels,
                key="ndvi_stack_file"
            )
            chosen_path = multiband_candidates[labels.index(chosen_label)]
            band_count = get_raster_band_count(chosen_path) or 2
            det_red, det_nir = ndvi_analyzer.detect_multiband_red_nir(
                chosen_path
            )
            band_options = list(range(1, band_count + 1))

            c1, c2 = st.columns(2)
            red_band = c1.selectbox(
                "RED band number",
                band_options,
                index=(det_red - 1) if det_red in band_options else 0,
                key="ndvi_red_band"
            )
            nir_band = c2.selectbox(
                "NIR band number",
                band_options,
                index=(
                    (det_nir - 1)
                    if det_nir in band_options
                    else min(1, len(band_options) - 1)
                ),
                key="ndvi_nir_band"
            )

            if red_band == nir_band:
                st.error("RED and NIR must use different band numbers.")
                can_run = False
            else:
                run_kwargs = {
                    "stack_file": chosen_path,
                    "red_band": red_band,
                    "nir_band": nir_band,
                }

    if st.button("Run NDVI Analysis", type="primary", disabled=not can_run):

        try:

            with st.spinner("Computing NDVI raster and statistics..."):
                ndvi_analyzer.run_ndvi(**run_kwargs)

            st.success("NDVI analysis completed.")

        except Exception as error:

            st.error(str(error))

    ndvi_report = load_json(OUTPUT_DIR / "NDVI" / "NDVI_REPORT.json")
    ndvi_preview = OUTPUT_DIR / "NDVI" / "LISS3_NDVI.png"
    ndvi_tif = OUTPUT_DIR / "NDVI" / "LISS3_NDVI.tif"
    ndvi_csv = OUTPUT_DIR / "NDVI" / "NDVI_SUMMARY.csv"

    if ndvi_report:

        stats = ndvi_report["statistics"]

        st.divider()
        st.subheader("NDVI Statistics")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean NDVI", f"{stats['mean']:.3f}")
        m2.metric("Min / Max", f"{stats['minimum']:.2f} / {stats['maximum']:.2f}")
        m3.metric("Vegetated (>= 0.2)", f"{stats['vegetated_percentage']:.1f}%")
        m4.metric(
            "Vegetated Area (km²)",
            f"{stats['vegetated_area_km2']:.2f}"
            if stats.get("vegetated_area_km2") is not None else "N/A"
        )

        st.caption(f"Source: {ndvi_report['inputs']['source_label']}")

        if ndvi_preview.exists():
            st.subheader("NDVI Map")
            st.image(str(ndvi_preview), width="stretch")

        if ndvi_report.get("land_cover_classes"):
            import pandas as pd
            st.subheader("Vegetation Class Distribution")
            df = pd.DataFrame(ndvi_report["land_cover_classes"])
            st.dataframe(df, width="stretch")

        st.subheader("Downloads")
        d1, d2, d3 = st.columns(3)
        if ndvi_tif.exists():
            d1.download_button(
                "Download NDVI GeoTIFF",
                ndvi_tif.read_bytes(),
                file_name=ndvi_tif.name,
                key="dl_ndvi_tif"
            )
        if ndvi_preview.exists():
            d2.download_button(
                "Download NDVI PNG",
                ndvi_preview.read_bytes(),
                file_name=ndvi_preview.name,
                key="dl_ndvi_png"
            )
        if ndvi_csv.exists():
            d3.download_button(
                "Download NDVI CSV",
                ndvi_csv.read_bytes(),
                file_name=ndvi_csv.name,
                key="dl_ndvi_csv"
            )


# ==========================================
# SPECTRAL INDICES
# ==========================================

elif page == "Spectral Indices":

    st.title("Geospatial Spectral Indices")

    st.write(
        "Compute pixel-by-pixel remote sensing indices across vegetation, water, "
        "urban built-up, burn severity, moisture stress, and snow cover."
    )

    with st.expander("Core Indices Reference & Sensor Band Cheatsheet", expanded=False):
        import pandas as pd
        ref_rows = [
            {
                "Index": k,
                "Formula": v["formula"],
                "Required Bands": ", ".join(v["required_bands"]),
                "Best Use & Watch-outs": v["use"],
            }
            for k, v in spectral_indices.INDICES.items()
        ]
        st.dataframe(pd.DataFrame(ref_rows), width="stretch", hide_index=True)

        st.markdown("**Sensor Band Mapping Cheatsheet**")
        sensor_rows = [
            {"Sensor": sname, **{b: (val or "—") for b, val in bmap.items()}}
            for sname, bmap in spectral_indices.SENSOR_BAND_CHEATSHEET.items()
        ]
        st.dataframe(pd.DataFrame(sensor_rows), width="stretch", hide_index=True)

    st.divider()

    # Source selection
    gee_tifs = sorted((OUTPUT_DIR / "GEE").glob("*.tif")) if (OUTPUT_DIR / "GEE").exists() else []
    source_options = ["Local LISS-3 Bands (data/)"]
    stack_path = OUTPUT_DIR / "PREPROCESSED" / "LISS3_MULTIBAND_STACK.tif"
    if stack_path.exists():
        source_options.append("Preprocessed Stack (LISS3_MULTIBAND_STACK.tif)")
    for gt in gee_tifs:
        source_options.append(f"GEE: {gt.name}")

    s_col, a_col = st.columns(2)
    chosen_source = s_col.selectbox(
        "Satellite Raster Source",
        source_options,
        key="si_source"
    )

    selected_raster_path = None
    default_tag = "LISS3_SCENE"
    if chosen_source.startswith("Preprocessed"):
        selected_raster_path = stack_path
        default_tag = "LISS3_STACK"
    elif chosen_source.startswith("GEE: "):
        fname = chosen_source.replace("GEE: ", "", 1)
        selected_raster_path = OUTPUT_DIR / "GEE" / fname
        default_tag = selected_raster_path.stem

    avail_sources = spectral_indices.get_available_band_sources(selected_raster_path)
    avail_bands = sorted(avail_sources.keys())
    avail_idx_names = spectral_indices.available_indices_for_bands(avail_bands)
    unavailable_idx = [k for k in spectral_indices.INDICES if k not in avail_idx_names]

    st.caption(
        f"Available bands: **{', '.join(avail_bands) if avail_bands else 'None'}**  |  "
        f"Supported indices: **{', '.join(avail_idx_names) if avail_idx_names else 'None'}**"
        + (f"  |  Missing bands for: {', '.join(unavailable_idx)}" if unavailable_idx else "")
    )

    # Optional AOI clipping
    aoi_mode = a_col.selectbox(
        "AOI Clipping Mode",
        ["Full Scene", "India District / State", "Custom Vector Upload"],
        key="si_aoi_mode"
    )

    si_aoi_gdf = None
    si_tag = default_tag

    if aoi_mode == "India District / State":
        states, all_districts, districts_by_state = vector_agent.list_states_and_districts()
        if states or all_districts:
            f1, f2, f3 = st.columns(3)
            si_lvl = f1.radio("Boundary", ["District", "State"], horizontal=True, key="si_lvl")
            if si_lvl == "District":
                st_opts = ["All States"] + sorted(districts_by_state.keys())
                st_idx = st_opts.index("TELANGANA") if "TELANGANA" in st_opts else 0
                si_st = f2.selectbox("State", st_opts, index=st_idx, key="si_st")
                d_opts = all_districts if si_st == "All States" else districts_by_state.get(si_st, [])
                d_idx = d_opts.index("MEDAK") if "MEDAK" in d_opts else 0
                si_dist = f3.selectbox("District", d_opts, index=d_idx, key="si_dist")
                if si_dist:
                    si_aoi_gdf, _ = vector_agent.load_admin_polygon(si_dist, level="district")
                    si_tag = si_dist
            else:
                st_idx = states.index("TELANGANA") if "TELANGANA" in states else 0
                si_st = f2.selectbox("State", states, index=st_idx, key="si_state_only")
                if si_st:
                    si_aoi_gdf, _ = vector_agent.load_admin_polygon(si_st, level="state")
                    si_tag = si_st
    elif aoi_mode == "Custom Vector Upload":
        cvecs = vector_agent.list_vector_files()
        if cvecs:
            vnames = [p.name for p in cvecs]
            cv_pick = st.selectbox("Select Vector AOI", vnames, key="si_custom_vec")
            vp = cvecs[vnames.index(cv_pick)]
            si_aoi_gdf = vector_agent.read_vector_file(vp)
            si_tag = vp.stem
        else:
            st.info("Upload a vector file on **Vector Analysis & AOI Clip** first.")

    selected_indices = st.multiselect(
        "Select Spectral Indices to Compute",
        options=list(spectral_indices.INDICES.keys()),
        default=avail_idx_names,
        key="si_multi"
    )

    if st.button(
        "Compute Selected Spectral Indices",
        type="primary",
        disabled=not selected_indices or not avail_bands
    ):
        try:
            with st.spinner(
                f"Computing {len(selected_indices)} spectral index/indices for {si_tag}..."
            ):
                si_res = spectral_indices.compute_multiple_indices(
                    index_names=selected_indices,
                    raster_path=selected_raster_path,
                    aoi_gdf=si_aoi_gdf,
                    tag_name=si_tag,
                )
            st.session_state.last_spectral_indices = si_res
            if si_res["computed"]:
                st.success(f"Computed {len(si_res['computed'])} index/indices for {si_tag}.")
            for sk_idx, sk_reason in si_res["skipped"].items():
                st.warning(f"Skipped {sk_idx}: {sk_reason}")
        except Exception as error:
            st.error(str(error))

    last_si = st.session_state.get("last_spectral_indices")
    if last_si and last_si.get("computed"):
        import pandas as pd
        st.divider()
        st.subheader(f"Spectral Indices Summary — {last_si['tag']}")
        st.dataframe(pd.DataFrame(last_si["summary_rows"]), width="stretch", hide_index=True)

        if last_si.get("summary_csv") and Path(last_si["summary_csv"]).exists():
            scsv = Path(last_si["summary_csv"])
            st.download_button(
                "Download All Indices Summary CSV",
                data=scsv.read_bytes(),
                file_name=scsv.name,
                key=f"si_dl_csv_{scsv.name}"
            )

        tabs = st.tabs(list(last_si["computed"].keys()))
        for tab, (idx_name, rep) in zip(tabs, last_si["computed"].items()):
            with tab:
                st.caption(f"**{rep['name']}** — `{rep['formula']}`  |  {rep['use']}")
                st.caption(f"Bands used: {rep['bands_used']}")
                ist = rep["statistics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Mean", f"{ist['mean']:.3f}")
                c2.metric("Median", f"{ist['median']:.3f}")
                c3.metric("Min / Max", f"{ist['minimum']:.2f} / {ist['maximum']:.2f}")
                c4.metric(
                    "Valid Area (km²)",
                    f"{ist['total_valid_area_km2']:.2f}"
                    if ist.get("total_valid_area_km2") is not None else "N/A"
                )
                if ist.get("scale_factor_applied", 1.0) != 1.0:
                    st.caption(
                        f"Auto-applied reflectance scale factor `{ist['scale_factor_applied']}` "
                        "for soil-adjusted additive constants."
                    )
                png_p = Path(rep["outputs"]["quicklook_png"])
                tif_p = Path(rep["outputs"]["geotiff"])
                if png_p.exists():
                    st.image(str(png_p), width="stretch")
                st.dataframe(pd.DataFrame(rep["classes"]), width="stretch", hide_index=True)
                d1, d2 = st.columns(2)
                if tif_p.exists():
                    d1.download_button(
                        f"Download {idx_name} GeoTIFF",
                        data=tif_p.read_bytes(),
                        file_name=tif_p.name,
                        key=f"si_tif_{tif_p.name}"
                    )
                if png_p.exists():
                    d2.download_button(
                        f"Download {idx_name} PNG",
                        data=png_p.read_bytes(),
                        file_name=png_p.name,
                        key=f"si_png_{png_p.name}"
                    )


# ==========================================
# DYNAMIC WORLD LULC
# ==========================================

elif page == "Dynamic World LULC":

    st.title("🗺️ Dynamic World Land Use / Land Cover (LULC)")
    st.caption(
        "Powered by Google Earth Engine (`GOOGLE/DYNAMICWORLD/V1`, 10 m global near-real-time LULC) · "
        "Clips directly to any Indian district, state, or custom vector AOI with exact class-wise area statistics."
    )

    with st.expander("Official Dynamic World 9-Class Legend", expanded=False):
        import pandas as pd
        leg_rows = [
            {"ID": cid, "Class": meta["name"], "Color Hex": meta["color"]}
            for cid, meta in lulc_agent.DW_CLASSES.items()
        ]
        st.dataframe(pd.DataFrame(leg_rows), width="stretch", hide_index=True)

    aoi_src_l = st.radio(
        "AOI Source",
        ["India District / State", "Global Place (World)", "Custom Vector Upload"],
        horizontal=True,
        key="lulc_aoi_src",
    )

    lulc_aoi_gdf = None
    lulc_aoi_name = None

    if aoi_src_l == "Global Place (World)":
        gp_query = st.text_input(
            "Enter any city, county, state, or country worldwide",
            value="Singapore",
            placeholder="e.g., London, Tokyo, Kenya, California, Paris, Singapore",
            key="lulc_global_q",
        )
        if gp_query.strip():
            try:
                lulc_aoi_gdf, gmeta = global_aoi.resolve_global_aoi(gp_query.strip())
                lulc_aoi_name = gmeta["name"]
                st.caption(f"Resolved: **{gmeta['display_name']}** (`{gmeta['source']}`)")
            except Exception as gerr:
                st.error(str(gerr))
    elif aoi_src_l == "India District / State":
        states, all_districts, districts_by_state = vector_agent.list_states_and_districts()
        if states or all_districts:
            lc1, lc2, lc3 = st.columns(3)
            l_lvl = lc1.radio("Boundary Level", ["District", "State"], horizontal=True, key="lulc_lvl")
            if l_lvl == "District":
                st_opts = ["All States"] + sorted(districts_by_state.keys())
                st_idx = st_opts.index("TELANGANA") if "TELANGANA" in st_opts else 0
                l_state = lc2.selectbox("State", st_opts, index=st_idx, key="lulc_state")
                d_opts = all_districts if l_state == "All States" else districts_by_state.get(l_state, [])
                d_idx = d_opts.index("ADILABAD") if "ADILABAD" in d_opts else 0
                lulc_aoi_name = lc3.selectbox("District", d_opts, index=d_idx, key="lulc_dist")
                if lulc_aoi_name:
                    lulc_aoi_gdf, _ = vector_agent.load_admin_polygon(lulc_aoi_name, level="district")
            else:
                st_idx = states.index("TELANGANA") if "TELANGANA" in states else 0
                lulc_aoi_name = lc2.selectbox("State", states, index=st_idx, key="lulc_state_only")
                if lulc_aoi_name:
                    lulc_aoi_gdf, _ = vector_agent.load_admin_polygon(lulc_aoi_name, level="state")
        else:
            st.warning("No India state/district shapefiles found under `shapefiles/`.")
    else:
        cvecs = vector_agent.list_vector_files()
        if cvecs:
            vnames = [p.name for p in cvecs]
            cv_pick = st.selectbox("Select Vector AOI", vnames, key="lulc_custom_vec")
            vp = cvecs[vnames.index(cv_pick)]
            lulc_aoi_gdf = vector_agent.read_vector_file(vp)
            lulc_aoi_name = vp.stem
        else:
            st.info("Upload a vector file on **Vector & AOI Clip** first.")

    dc1, dc2, dc3, dc4 = st.columns(4)
    l_start = dc1.date_input("Start Date", value=date.today() - timedelta(days=90), key="lulc_start")
    l_end = dc2.date_input("End Date", value=date.today(), key="lulc_end")
    l_stat_scale = dc3.selectbox("Area Stats Scale", [10, 30, 50, 100], index=1, key="lulc_stat_scale")
    l_drive = dc4.checkbox("Export 10m to Google Drive", value=False, key="lulc_drive_chk")

    btn_txt = (
        f"Queue 10m Drive Export for {lulc_aoi_name or 'AOI'}"
        if l_drive
        else f"Fetch & Analyze Dynamic World LULC ({lulc_aoi_name or 'AOI'})"
    )

    if st.button(btn_txt, type="primary", disabled=(lulc_aoi_gdf is None)):
        try:
            if l_drive:
                with st.spinner("Queuing 10m Dynamic World export to Google Drive..."):
                    exp = lulc_agent.export_lulc_to_drive(
                        lulc_aoi_gdf,
                        lulc_aoi_name,
                        start_date=l_start.isoformat(),
                        end_date=l_end.isoformat(),
                        scale=10,
                    )
                st.success(f"Drive export queued! Task ID: `{exp['task_id']}` (Folder: `{exp['drive_folder']}`).")
            else:
                with st.spinner(
                    f"Clipping Dynamic World V1 LULC and computing area stats for {lulc_aoi_name}..."
                ):
                    rep = lulc_agent.run_lulc_analysis(
                        lulc_aoi_gdf,
                        lulc_aoi_name,
                        start_date=l_start.isoformat(),
                        end_date=l_end.isoformat(),
                        stat_scale=int(l_stat_scale),
                    )
                st.session_state.last_lulc_report = rep
                st.success(
                    f"Done! Dominant class: **{rep['dominant_class']} ({rep['dominant_percentage']:.1f}%)** "
                    f"across **{rep['total_area_km2']:,.1f} km²** ({rep['scenes_used']} scenes)."
                )
        except Exception as err:
            st.error(str(err))

    lulc_rep = st.session_state.get("last_lulc_report") or load_json(
        OUTPUT_DIR / "LULC" / "LULC_LATEST_REPORT.json"
    )
    if lulc_rep:
        import pandas as pd
        st.divider()
        st.subheader(f"Dynamic World LULC Results — {lulc_rep['aoi_name']}")

        cls_df = pd.DataFrame(lulc_rep["classes"])
        crops_row = next((r for r in lulc_rep["classes"] if r["class_name"] == "Crops"), None)
        trees_row = next((r for r in lulc_rep["classes"] if r["class_name"] == "Trees"), None)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Dominant Class", f"{lulc_rep['dominant_class']} ({lulc_rep['dominant_percentage']:.1f}%)")
        m2.metric("Total Area", f"{lulc_rep['total_area_km2']:,.1f} km²")
        m3.metric("Crops / Trees", f"{crops_row['percentage'] if crops_row else 0:.1f}% / {trees_row['percentage'] if trees_row else 0:.1f}%")
        m4.metric("Scenes Used", lulc_rep["scenes_used"])

        st.caption(
            f"Window: {lulc_rep['date_range']['start']} → {lulc_rep['date_range']['end']} · "
            f"Stats scale: {lulc_rep['stat_scale_meters']} m · Map scale: {lulc_rep['map_scale_meters']} m · "
            f"CRS: {lulc_rep['crs']}"
        )

        lulc_png = Path(lulc_rep["outputs"]["quicklook_png"])
        vcol1, vcol2 = st.columns([1.25, 1])
        with vcol1:
            if lulc_png.exists():
                st.image(str(lulc_png), width="stretch")
        with vcol2:
            st.markdown("**Class Area Breakdown (km²)**")
            chart_df = cls_df[cls_df["area_km2"] > 0].set_index("class_name")["area_km2"]
            st.bar_chart(chart_df)

        st.dataframe(
            cls_df[["class_id", "class_name", "area_km2", "area_ha", "percentage"]],
            width="stretch",
            hide_index=True,
        )

        d1, d2, d3 = st.columns(3)
        gtif = Path(lulc_rep["outputs"]["geotiff"])
        scsv = Path(lulc_rep["outputs"]["stats_csv"])
        if gtif.exists():
            d1.download_button("Download LULC GeoTIFF", gtif.read_bytes(), file_name=gtif.name, key=f"lulc_tif_{gtif.name}", width="stretch")
        if lulc_png.exists():
            d2.download_button("Download LULC Map PNG", lulc_png.read_bytes(), file_name=lulc_png.name, key=f"lulc_png_{lulc_png.name}", width="stretch")
        if scsv.exists():
            d3.download_button("Download LULC Stats CSV", scsv.read_bytes(), file_name=scsv.name, key=f"lulc_csv_{scsv.name}", width="stretch")


# ==========================================
# FOUNDATION MODELS (ALPHAEARTH + OPEN BUILDINGS)
# ==========================================

elif page == "Foundation Models (GFM)":

    st.title("🧬 Geospatial Foundation Models")
    st.caption(
        "Zero-GPU cloud foundation models via Google Earth Engine: "
        "**Google AlphaEarth Foundations** (64-dim annual 10 m embeddings, `2017–2025`) & "
        "**Google Open Buildings Temporal V1** (`2016–2023`). Works for **India & Global AOIs**."
    )

    gfm_src = st.radio(
        "AOI Source",
        ["India District / State", "Global Place (World)", "Custom Vector Upload"],
        horizontal=True,
        key="gfm_aoi_src",
    )

    gfm_aoi_gdf = None
    gfm_aoi_name = None

    if gfm_src == "India District / State":
        states, all_districts, districts_by_state = vector_agent.list_states_and_districts()
        if states or all_districts:
            fc1, fc2, fc3 = st.columns(3)
            flvl = fc1.radio("Level", ["District", "State"], horizontal=True, key="gfm_lvl")
            if flvl == "District":
                st_opts = ["All States"] + sorted(districts_by_state.keys())
                st_idx = st_opts.index("TELANGANA") if "TELANGANA" in st_opts else 0
                f_st = fc2.selectbox("State", st_opts, index=st_idx, key="gfm_state")
                d_opts = all_districts if f_st == "All States" else districts_by_state.get(f_st, [])
                d_idx = d_opts.index("ADILABAD") if "ADILABAD" in d_opts else 0
                gfm_aoi_name = fc3.selectbox("District", d_opts, index=d_idx, key="gfm_dist")
                if gfm_aoi_name:
                    gfm_aoi_gdf, _ = vector_agent.load_admin_polygon(gfm_aoi_name, level="district")
            else:
                st_idx = states.index("TELANGANA") if "TELANGANA" in states else 0
                gfm_aoi_name = fc2.selectbox("State", states, index=st_idx, key="gfm_state_only")
                if gfm_aoi_name:
                    gfm_aoi_gdf, _ = vector_agent.load_admin_polygon(gfm_aoi_name, level="state")
    elif gfm_src == "Global Place (World)":
        gq = st.text_input("Global Place", value="Hyderabad", key="gfm_global_q")
        if gq.strip():
            try:
                gfm_aoi_gdf, gmeta = global_aoi.resolve_global_aoi(gq.strip())
                gfm_aoi_name = gmeta["name"]
                st.caption(f"Resolved: **{gmeta['display_name']}** (`{gmeta['source']}`)")
            except Exception as err:
                st.error(str(err))
    else:
        cvecs = vector_agent.list_vector_files()
        if cvecs:
            vnames = [p.name for p in cvecs]
            vp_pick = st.selectbox("Select Vector AOI", vnames, key="gfm_cvec")
            vp = cvecs[vnames.index(vp_pick)]
            gfm_aoi_gdf = vector_agent.read_vector_file(vp)
            gfm_aoi_name = vp.stem
        else:
            st.info("Upload a vector file on **Vector & AOI Clip** first.")

    st.divider()
    tab_chg, tab_cls, tab_ob = st.tabs([
        "🔥 AlphaEarth Change Detection",
        "🧩 Zero-Label Clustering",
        "🏙️ Open Buildings Growth",
    ])

    with tab_chg:
        st.write("Detects real physical change (urban sprawl, deforestation, solar farms, reservoirs) using **64-dim cosine distance** with zero labeled training data.")
        yc1, yc2, yc3 = st.columns(3)
        y1 = yc1.selectbox("Start Year", foundation_model_agent.ALPHAEARTH_YEARS, index=2, key="ae_y1")
        y2 = yc2.selectbox("End Year", foundation_model_agent.ALPHAEARTH_YEARS, index=len(foundation_model_agent.ALPHAEARTH_YEARS) - 1, key="ae_y2")
        thr = yc3.slider("Hotspot Threshold", 0.05, 0.40, 0.15, 0.01, key="ae_thr")

        if st.button("Run AlphaEarth Change Detection", type="primary", disabled=(gfm_aoi_gdf is None or y1 == y2)):
            with st.spinner(f"Computing AlphaEarth 64-dim cosine change ({y1} → {y2}) for {gfm_aoi_name}..."):
                try:
                    rep = foundation_model_agent.run_alphaearth_change(gfm_aoi_gdf, gfm_aoi_name, year_start=y1, year_end=y2, hotspot_threshold=thr)
                    st.session_state.gfm_last_chg = rep
                    st.success("AlphaEarth change detection complete!")
                except Exception as err:
                    st.error(str(err))

        rc = st.session_state.get("gfm_last_chg")
        if rc:
            sc = rc["statistics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mean Change", f"{sc['mean']:.3f}")
            m2.metric("95th Percentile", f"{sc['p95']:.3f}")
            m3.metric("Hotspot Area", f"{sc['hotspot_area_km2']:,.1f} km²")
            m4.metric("Hotspot Share", f"{sc['hotspot_percentage']:.1f}%")
            st.image(rc["outputs"]["quicklook_png"], width="stretch")
            tif_p = Path(rc["outputs"]["geotiff"])
            if tif_p.exists():
                st.download_button("Download Change GeoTIFF", tif_p.read_bytes(), file_name=tif_p.name, key="gfm_dl_chg_tif")

    with tab_cls:
        st.write("Unsupervised **K-Means land-zone clustering** directly on AlphaEarth's 64-dim embeddings (zero labels needed).")
        kc1, kc2 = st.columns(2)
        ky = kc1.selectbox("Year", foundation_model_agent.ALPHAEARTH_YEARS, index=len(foundation_model_agent.ALPHAEARTH_YEARS) - 1, key="ae_cl_y")
        knum = kc2.slider("Number of Clusters", 3, 10, 6, key="ae_cl_k")

        if st.button("Run Zero-Label Clustering", type="primary", disabled=(gfm_aoi_gdf is None)):
            with st.spinner(f"Clustering {gfm_aoi_name} into {knum} AlphaEarth zones ({ky})..."):
                try:
                    rep = foundation_model_agent.run_alphaearth_clustering(gfm_aoi_gdf, gfm_aoi_name, year=ky, n_clusters=knum)
                    st.session_state.gfm_last_cls = rep
                    st.success("AlphaEarth clustering complete!")
                except Exception as err:
                    st.error(str(err))

        rcl = st.session_state.get("gfm_last_cls")
        if rcl:
            import pandas as pd
            st.image(rcl["outputs"]["quicklook_png"], width="stretch")
            st.dataframe(pd.DataFrame(rcl["clusters"]), width="stretch", hide_index=True)
            tif_p = Path(rcl["outputs"]["geotiff"])
            if tif_p.exists():
                st.download_button("Download Clusters GeoTIFF", tif_p.read_bytes(), file_name=tif_p.name, key="gfm_dl_cl_tif")

    with tab_ob:
        st.write("Tracks **building footprints, heights (m), and estimated counts** using Google Open Buildings Temporal V1 (`2016–2023`).")
        oc1, oc2 = st.columns(2)
        oy1 = oc1.selectbox("Start Year", foundation_model_agent.OPEN_BUILDINGS_YEARS, index=0, key="ob_y1")
        oy2 = oc2.selectbox("End Year", foundation_model_agent.OPEN_BUILDINGS_YEARS, index=len(foundation_model_agent.OPEN_BUILDINGS_YEARS) - 1, key="ob_y2")

        if st.button("Run Open Buildings Growth Analysis", type="primary", disabled=(gfm_aoi_gdf is None or oy1 == oy2)):
            with st.spinner(f"Analyzing Open Buildings ({oy1} → {oy2}) for {gfm_aoi_name}..."):
                try:
                    rep = foundation_model_agent.run_open_buildings_analysis(gfm_aoi_gdf, gfm_aoi_name, year_start=oy1, year_end=oy2)
                    st.session_state.gfm_last_ob = rep
                    st.success("Open Buildings analysis complete!")
                except Exception as err:
                    st.error(str(err))

        rob = st.session_state.get("gfm_last_ob")
        if rob:
            s1, s2 = rob["stats_start"], rob["stats_end"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Buildings ({rob['year_start']})", f"{s1['estimated_buildings']:,}")
            m2.metric(f"Buildings ({rob['year_end']})", f"{s2['estimated_buildings']:,}")
            m3.metric("Growth %", f"{rob['building_growth_pct']:+.1f}%")
            m4.metric("Max Height", f"{s2['max_height_m']:.1f} m")
            st.image(rob["outputs"]["quicklook_png"], width="stretch")
            tif_p = Path(rob["outputs"]["geotiff"])
            if tif_p.exists():
                st.download_button("Download Building Growth GeoTIFF", tif_p.read_bytes(), file_name=tif_p.name, key="gfm_dl_ob_tif")


# ==========================================
# VECTOR ANALYSIS & AOI CLIP
# ==========================================

elif page == "Vector Analysis & AOI Clip":

    st.title("Vector Analysis & AOI Clip")

    st.write(
        "Use the uploaded **India State & District shapefiles** as AOI boundaries "
        "or upload your own vector files to check projection/CRS, compute area, "
        "clip satellite data, run AOI NDVI, and export clipped AOIs."
    )

    # ------------------------------------------
    # INDIA STATE & DISTRICT AOI SELECTOR
    # ------------------------------------------
    admin_shps = vector_agent.find_admin_shapefiles()
    if admin_shps["district"] or admin_shps["state"]:
        st.subheader("🇮🇳 India State & District Boundary AOI")

        states, all_districts, districts_by_state = (
            vector_agent.list_states_and_districts()
        )
        raster_targets_admin = vector_agent.list_raster_targets()
        ref_for_check = raster_targets_admin[0] if raster_targets_admin else None

        overlap_dists = (
            vector_agent.get_overlapping_admin_areas(ref_for_check, level="district")
            if ref_for_check else []
        )

        if overlap_dists:
            st.caption(
                f"Districts overlapping current satellite scene (`{ref_for_check.name}`): "
                + ", ".join(overlap_dists)
            )

        a1, a2, a3 = st.columns(3)
        boundary_level = a1.radio(
            "Boundary Level",
            ["District", "State"],
            horizontal=True,
            key="admin_level"
        )

        if boundary_level == "District":
            state_filter_options = ["All States"] + sorted(districts_by_state.keys())
            default_state_idx = (
                state_filter_options.index("TELANGANA")
                if "TELANGANA" in state_filter_options else 0
            )
            chosen_state = a2.selectbox(
                "Filter by State",
                state_filter_options,
                index=default_state_idx,
                key="admin_state_filter"
            )
            dist_options = (
                all_districts
                if chosen_state == "All States"
                else districts_by_state.get(chosen_state, [])
            )
            default_dist_idx = 0
            if "ADILABAD" in dist_options:
                default_dist_idx = dist_options.index("ADILABAD")
            selected_admin_name = a3.selectbox(
                "Select District",
                dist_options,
                index=default_dist_idx,
                key="admin_district_select"
            )
            admin_level_key = "district"
        else:
            default_st_idx = states.index("TELANGANA") if "TELANGANA" in states else 0
            selected_admin_name = a2.selectbox(
                "Select State",
                states,
                index=default_st_idx,
                key="admin_state_select"
            )
            admin_level_key = "state"

        admin_raster_labels = [
            f"{p.name} ({p.parent.name})" for p in raster_targets_admin
        ]
        chosen_admin_raster = st.selectbox(
            "Target Satellite Raster (for CRS check & clipping)",
            admin_raster_labels if admin_raster_labels else ["No rasters found"],
            key="admin_target_raster"
        )
        chosen_admin_raster_path = (
            raster_targets_admin[admin_raster_labels.index(chosen_admin_raster)]
            if raster_targets_admin else None
        )

        b1, b2 = st.columns(2)
        if b1.button("Clip Selected AOI & Export", key="btn_admin_clip"):
            try:
                with st.spinner(f"Extracting {selected_admin_name} and clipping..."):
                    aoi_gdf, match = vector_agent.load_admin_polygon(
                        selected_admin_name, level=admin_level_key
                    )
                    # Export polygon & run standard clip against selected raster
                    tmp_gpkg = vector_agent.VECTOR_OUT_DIR / f"_selected_{admin_level_key}.gpkg"
                    aoi_gdf.to_file(tmp_gpkg, driver="GPKG")
                    vector_agent.run_vector_analysis(
                        vector_path=tmp_gpkg,
                        raster_path=chosen_admin_raster_path,
                        clip_vector=True,
                        clip_raster=True,
                        fix_invalid=True,
                    )
                    vector_agent.export_admin_aoi(
                        aoi_gdf,
                        match["name"],
                        raster_crs=(
                            vector_agent._get_raster_bounds_polygon(chosen_admin_raster_path)[1]
                            if chosen_admin_raster_path else None
                        ),
                    )
                    tmp_gpkg.unlink(missing_ok=True)
                st.success(f"Completed AOI clip & export for {selected_admin_name}.")
            except Exception as error:
                st.error(str(error))

        if b2.button("Clip AOI & Run NDVI", type="primary", key="btn_admin_ndvi"):
            try:
                with st.spinner(f"Clipping {selected_admin_name} AOI and computing NDVI..."):
                    aoi_ndvi_result = vector_agent.run_aoi_ndvi(
                        selected_admin_name, level=admin_level_key
                    )
                st.session_state.last_aoi_ndvi = aoi_ndvi_result
                if aoi_ndvi_result["status"] == "SUCCESS":
                    st.success(aoi_ndvi_result["message"])
                else:
                    st.warning(aoi_ndvi_result["message"])
            except Exception as error:
                st.error(str(error))

        last_aoi = st.session_state.get("last_aoi_ndvi")
        if last_aoi:
            info = last_aoi["aoi"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("AOI", info["name"])
            m2.metric(
                "AOI Area (km²)",
                f"{info['total_area_km2']:.2f}" if info.get("total_area_km2") is not None else "N/A"
            )
            m3.metric("Overlap", f"{info['overlap_percentage']:.1f}%")
            if last_aoi.get("ndvi"):
                m4.metric("Mean NDVI", f"{last_aoi['ndvi']['statistics']['mean']:.3f}")
            else:
                m4.metric("Mean NDVI", "No overlap")

            if last_aoi["status"] == "NO_OVERLAP" and last_aoi.get("overlapping_districts"):
                st.info(
                    "Districts overlapping the current satellite scene: "
                    + ", ".join(last_aoi["overlapping_districts"])
                )

            p_cols = st.columns(2 if last_aoi.get("ndvi") else 1)
            ov_map = Path(info["overview_map"])
            if ov_map.exists():
                p_cols[0].image(str(ov_map), caption=f"{info['name']} vs Satellite Extent", width="stretch")
            if last_aoi.get("ndvi"):
                nd_png = Path(last_aoi["ndvi"]["outputs"]["quicklook_png"])
                if nd_png.exists():
                    p_cols[1].image(str(nd_png), caption=f"Clipped NDVI: {info['name']}", width="stretch")
                import pandas as pd
                st.dataframe(pd.DataFrame(last_aoi["ndvi"]["land_cover_classes"]), width="stretch")

        st.divider()

    st.subheader("Custom Vector Upload")

    uploaded_vectors = st.file_uploader(
        "Upload Vector AOI files",
        type=[
            "zip", "geojson", "json", "gpkg", "kml",
            "shp", "dbf", "shx", "prj", "cpg"
        ],
        accept_multiple_files=True,
        key="vector_uploader"
    )

    if st.button("Save Vector Data"):
        if uploaded_vectors:
            saved_vec = save_uploaded_vectors(uploaded_vectors)
            if saved_vec:
                st.success(f"Saved {len(saved_vec)} vector file(s).")
                for name in saved_vec:
                    st.write("✓", name)
            else:
                st.warning("No supported vector files selected.")
        else:
            st.warning("Select vector files first.")

    st.divider()

    vector_files = vector_agent.list_vector_files()
    raster_targets = vector_agent.list_raster_targets()

    if not vector_files:
        st.info(
            "No vector files available yet. Upload a `.zip` shapefile, "
            "`.geojson`, `.gpkg`, or `.kml` above to begin."
        )
    else:
        col_v, col_r = st.columns(2)

        vec_labels = [p.name for p in vector_files]
        selected_vec_name = col_v.selectbox(
            "Select Vector AOI",
            vec_labels,
            key="selected_vector_file"
        )
        selected_vec_path = vector_files[vec_labels.index(selected_vec_name)]

        raster_labels = ["None (Vector check only)"] + [
            f"{p.name} ({p.parent.name})" for p in raster_targets
        ]
        selected_raster_label = col_r.selectbox(
            "Reference Satellite Raster (for CRS check & clipping)",
            raster_labels,
            index=1 if raster_targets else 0,
            key="selected_vector_raster"
        )
        selected_raster_path = (
            None
            if selected_raster_label == "None (Vector check only)"
            else raster_targets[raster_labels.index(selected_raster_label) - 1]
        )

        opt1, opt2, opt3 = st.columns(3)
        fix_invalid = opt1.checkbox("Fix invalid geometries", value=True)
        do_clip_vector = opt2.checkbox(
            "Clip vector to satellite extent",
            value=True,
            disabled=(selected_raster_path is None)
        )
        do_clip_raster = opt3.checkbox(
            "Clip satellite raster to AOI",
            value=True,
            disabled=(selected_raster_path is None)
        )

        if st.button("Run Vector Analysis & Clip AOI", type="primary"):
            try:
                with st.spinner("Checking projection, calculating area, and clipping AOI..."):
                    vector_agent.run_vector_analysis(
                        vector_path=selected_vec_path,
                        raster_path=selected_raster_path,
                        clip_vector=do_clip_vector,
                        clip_raster=do_clip_raster,
                        fix_invalid=fix_invalid,
                    )
                st.success("Vector analysis completed.")
            except Exception as error:
                st.error(str(error))

    vec_report = load_json(
        OUTPUT_DIR / "VECTOR" / "VECTOR_ANALYSIS_REPORT.json"
    )

    if vec_report:
        s = vec_report["summary"]

        st.divider()
        st.subheader("Projection, Geometry & Area Summary")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Valid Features", s["feature_count_valid"])
        m2.metric(
            "Total Area (km²)",
            f"{s['total_area_km2']:.2f}"
            if s.get("total_area_km2") is not None else "N/A"
        )
        m3.metric(
            "Total Area (ha)",
            f"{s['total_area_ha']:.1f}"
            if s.get("total_area_ha") is not None else "N/A"
        )
        m4.metric(
            "Overlap with Raster",
            f"{s['overlap_percentage']:.1f}%"
            if s.get("overlap_percentage") is not None else "—"
        )

        st.write(f"**Vector CRS:** `{s['vector_crs'] or 'MISSING'}`")
        if s.get("reference_raster"):
            st.write(
                f"**Satellite Raster:** `{s['reference_raster']}` "
                f"(CRS: `{s['reference_raster_crs']}`)"
            )
        st.write(f"**Projection Status:** `{s['projection_status']}`")
        st.write(
            f"**Geometry Types:** {', '.join(s['geometry_types'])}  |  "
            f"**Invalid (before → after):** {s['invalid_geometries_before']} → {s['invalid_geometries_after']}  |  "
            f"**Null/Empty skipped:** {s['null_or_empty_geometries']}"
        )

        if s["projection_status"] == "REPROJECTED_TO_RASTER":
            st.info("Vector CRS differed from the satellite raster and was reprojected automatically.")
        elif s["projection_status"] == "MISSING_VECTOR_CRS":
            st.error("Vector file is missing a CRS definition (e.g., missing `.prj` file).")
        elif s["projection_status"] == "MATCH":
            st.success("Vector CRS matches the satellite raster CRS.")

        for warn in vec_report.get("warnings", []):
            st.warning(warn)

        # Visual Previews
        overview_map = Path(vec_report["overview_map"])
        clipped_raster_info = vec_report.get("clipped_raster")
        clipped_png = (
            Path(clipped_raster_info["quicklook_png"])
            if clipped_raster_info and clipped_raster_info.get("quicklook_png")
            else None
        )

        img_cols = st.columns(2 if (clipped_png and clipped_png.exists()) else 1)
        if overview_map.exists():
            with img_cols[0]:
                st.subheader("AOI vs Satellite Extent")
                st.image(str(overview_map), width="stretch")
        if clipped_png and clipped_png.exists():
            with img_cols[1]:
                st.subheader("Clipped Satellite AOI")
                st.image(str(clipped_png), width="stretch")

        # Feature summary table
        feat_csv = Path(vec_report["features_csv"])
        if feat_csv.exists():
            import pandas as pd
            st.subheader("Feature Summary")
            st.dataframe(pd.read_csv(feat_csv), width="stretch")

        # Downloads
        st.subheader("Exported Clipped AOI Downloads")
        dl_items = []
        if clipped_raster_info and Path(clipped_raster_info["clipped_geotiff"]).exists():
            dl_items.append(("Clipped Raster GeoTIFF", Path(clipped_raster_info["clipped_geotiff"])))
        clipped_vec = vec_report.get("clipped_vector")
        if clipped_vec:
            if clipped_vec.get("geojson") and Path(clipped_vec["geojson"]).exists():
                dl_items.append(("Clipped AOI GeoJSON", Path(clipped_vec["geojson"])))
            if clipped_vec.get("gpkg") and Path(clipped_vec["gpkg"]).exists():
                dl_items.append(("Clipped AOI GeoPackage", Path(clipped_vec["gpkg"])))
            if clipped_vec.get("shapefile_zip") and Path(clipped_vec["shapefile_zip"]).exists():
                dl_items.append(("Clipped AOI Shapefile (.zip)", Path(clipped_vec["shapefile_zip"])))
        if feat_csv.exists():
            dl_items.append(("Feature Summary CSV", feat_csv))
        rep_json = OUTPUT_DIR / "VECTOR" / "VECTOR_ANALYSIS_REPORT.json"
        if rep_json.exists():
            dl_items.append(("Vector Report JSON", rep_json))

        if dl_items:
            cols = st.columns(min(3, len(dl_items)))
            for i, (label, path) in enumerate(dl_items):
                cols[i % len(cols)].download_button(
                    f"Download {label}",
                    data=path.read_bytes(),
                    file_name=path.name,
                    key=f"vec_dl_{path.name}"
                )


# ==========================================
# DECISION INTELLIGENCE (MCDA + WHAT-IF)
# ==========================================

elif page == "Decision Intelligence":

    import pandas as pd
    import geopandas as gpd

    st.title("🧭 Spatial Decision Intelligence")
    st.caption(
        "Turn Earth Observation layers (LULC, SRTM DEM, CHIRPS, Sentinel-1 SAR, AlphaEarth, Open Buildings 2.5D, OSM POIs) "
        "into ranked, constraint-checked GeoJSON recommendations with OSRM drive times and What-If sensitivity weights."
    )

    di_c1, di_c2 = st.columns([1.2, 1.3])
    with di_c1:
        di_aoi_mode = st.radio(
            "Study Area Source",
            ["India District / State", "Global Place (OSM / GAUL)"],
            horizontal=True,
            key="di_aoi_mode",
        )
        if di_aoi_mode == "India District / State":
            _, di_dists, _ = vector_agent.list_states_and_districts()
            default_idx = di_dists.index("ADILABAD") if "ADILABAD" in di_dists else 0
            di_aoi_name = st.selectbox("Select District", di_dists, index=default_idx, key="di_dist_sel")
            di_aoi_level = "district"
        else:
            di_aoi_name = st.text_input("Enter Global City / Region", value="Singapore", key="di_global_txt")
            di_aoi_level = "global"

    with di_c2:
        arch_labels = {
            "facility_siting": "🏥 Facility & Emergency Shelter Siting",
            "flood_priority": "🌊 All-Weather Flood Risk & Relief Priority (SAR + DEM + Rain)",
            "urban_growth_targeting": "🏙️ Urban Expansion & Infrastructure Targeting (AlphaEarth + 2.5D)",
            "agri_drought": "🌾 Precision Agriculture & Drought Stress Intelligence (NDVI + Rain + Temp)",
            "forest_fire_risk": "🔥 Wildfire Burn & Forest Conservation Intelligence (dNBR + Slope + Temp)",
        }
        di_arch = st.selectbox(
            "Decision Problem",
            list(arch_labels.keys()),
            format_func=lambda k: arch_labels[k],
            key="di_arch_sel",
        )
        di_fetch_missing = st.checkbox(
            "Fetch fresh cloud evidence if not already cached on disk (LULC / DEM / SAR / POIs)",
            value=False,
            key="di_fetch_chk",
        )

    cfg_arch = decision_agent.ARCHETYPE_CONFIGS[di_arch]
    st.markdown("#### 🎛️ What-If Criterion Weights (Auto-Normalized)")
    w_cols = st.columns(len(cfg_arch["weights"]))
    di_weights = {}
    for idx_w, (wk, wv) in enumerate(cfg_arch["weights"].items()):
        di_weights[wk] = w_cols[idx_w].slider(
            wk.replace("_", " ").title(),
            min_value=0.0,
            max_value=1.0,
            value=float(wv),
            step=0.05,
            key=f"di_w_{di_arch}_{wk}",
        )

    if st.button("🚀 Run Decision Intelligence", type="primary", width="stretch", key="di_run_btn"):
        try:
            with st.spinner(f"Loading AOI `{di_aoi_name}` and fusing spatial evidence..."):
                di_gdf, di_match = vector_agent.load_admin_polygon(di_aoi_name, level=di_aoi_level)
                resolved_name = di_match["name"]

                if di_fetch_missing:
                    req_tools = cfg_arch["required_tools"]
                    for rt in req_tools:
                        if rt == "compute_lulc":
                            lulc_agent.run_lulc_analysis(di_gdf, resolved_name)
                        elif rt == "srtm_dem":
                            climate_terrain_agent.run_terrain_analysis(di_gdf, resolved_name)
                        elif rt == "chirps_rainfall":
                            climate_terrain_agent.run_rainfall_analysis(di_gdf, resolved_name)
                        elif rt == "sar_flood":
                            sar_agent.run_sar_flood_analysis(di_gdf, resolved_name)
                        elif rt == "alphaearth_change":
                            foundation_model_agent.run_alphaearth_change(di_gdf, resolved_name)
                        elif rt == "open_buildings":
                            foundation_model_agent.run_open_buildings_analysis(di_gdf, resolved_name)
                        elif rt == "find_pois":
                            poi_agent.find_pois(di_gdf, resolved_name, category="hospitals")
                        elif rt == "era5_temperature":
                            climate_terrain_agent.run_temperature_analysis(di_gdf, resolved_name)
                        elif rt == "compute_index_change":
                            index_change_agent.run_index_change(di_gdf, resolved_name, index_type="NBR", year_start=2021, year_end=2025)
                        elif rt == "compute_ndvi":
                            g_tif = gee_agent.download_gee_aoi(di_gdf, resolved_name, run_ndvi_after=False)["output_geotiff"]
                            ndvi_analyzer.compute_ndvi_for_aoi(di_gdf, resolved_name, stack_file=g_tif, red_band=3, nir_band=4)

                di_rep = decision_agent.run_decision_analysis(
                    di_gdf,
                    resolved_name,
                    archetype=di_arch,
                    weights_override=di_weights,
                )
                st.session_state["last_decision_report"] = di_rep
        except Exception as di_err:
            st.error(f"Decision Intelligence failed: {di_err}")

    di_rep = st.session_state.get("last_decision_report")
    if di_rep:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Feasible Zones", f"{di_rep['feasible_zones']} / {di_rep['total_zones']}")
        k2.metric("Excluded (Constraints)", str(di_rep["excluded_zones"]))
        k3.metric("Top-1 Robustness (±15%)", f"{di_rep['top1_sensitivity_robustness_pct']:.0f}%")
        top1_rec = di_rep["top_recommendations"][0] if di_rep.get("top_recommendations") else {}
        k4.metric("Top-1 Zone", f"{top1_rec.get('zone_id', '—')} ({top1_rec.get('priority_score', 0):.3f})")

        st.caption(f"**Evidence Layers Fused ({len(di_rep.get('evidence_layers_fused', []))}):** {', '.join(di_rep.get('evidence_layers_fused', [])) or 'Grid baseline'}")

        if di_rep.get("recommended_actions"):
            st.markdown("#### 🎯 Domain Action Recommendations")
            for act in di_rep["recommended_actions"]:
                st.success(act)

        m_col1, m_col2 = st.columns([1.15, 1.15])
        with m_col1:
            png_p = Path(di_rep["outputs"]["quicklook_png"])
            if png_p.exists():
                st.image(str(png_p), caption=di_rep["module"], width="stretch")
        with m_col2:
            st.markdown("#### Interactive Esri Map (Top-3 Highlighted)")
            try:
                import folium
                from streamlit_folium import st_folium
                gj_p = Path(di_rep["outputs"]["geojson"])
                dz_gdf = gpd.read_file(gj_p)
                ctr = dz_gdf.geometry.union_all().centroid
                fmap = folium.Map(location=[ctr.y, ctr.x], zoom_start=9, tiles=None)
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                    name="ESRI World Street Map",
                    attr="Esri",
                ).add_to(fmap)
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    name="ESRI World Imagery",
                    attr="Esri",
                ).add_to(fmap)

                def _zone_style(feat):
                    props = feat.get("properties") or {}
                    rk = props.get("rank", 0)
                    if props.get("excluded"):
                        return {"fillColor": "#334155", "color": "#475569", "weight": 0.6, "fillOpacity": 0.35}
                    if rk == 1:
                        return {"fillColor": "#FACC15", "color": "#FACC15", "weight": 2.5, "fillOpacity": 0.55}
                    if rk == 2:
                        return {"fillColor": "#06B6D4", "color": "#06B6D4", "weight": 2.2, "fillOpacity": 0.45}
                    if rk == 3:
                        return {"fillColor": "#10B981", "color": "#10B981", "weight": 2.0, "fillOpacity": 0.45}
                    return {"fillColor": "#6366F1", "color": "#1E293B", "weight": 0.5, "fillOpacity": 0.25}

                folium.GeoJson(
                    dz_gdf.__geo_interface__,
                    name="Decision Zones",
                    style_function=_zone_style,
                    tooltip=folium.GeoJsonTooltip(fields=["zone_id", "rank", "priority_score", "suitability_tier", "rationale"]),
                ).add_to(fmap)
                folium.LayerControl().add_to(fmap)
                st_folium(fmap, height=440, width="stretch", returned_objects=[])
            except Exception as map_err:
                st.warning(f"Interactive map preview unavailable: {map_err}")

        st.markdown("#### 🏆 Top-5 Recommended Zones (with OSRM Road Drive Times)")
        if di_rep.get("top_recommendations"):
            st.dataframe(pd.DataFrame(di_rep["top_recommendations"]), width="stretch", hide_index=True)

        dl1, dl2 = st.columns(2)
        gj_file = Path(di_rep["outputs"]["geojson"])
        csv_file = Path(di_rep["outputs"]["top5_csv"])
        if gj_file.exists():
            dl1.download_button("Download Decision Zones GeoJSON", data=gj_file.read_bytes(), file_name=gj_file.name, key="di_dl_gj", width="stretch")
        if csv_file.exists():
            dl2.download_button("Download Top-5 CSV", data=csv_file.read_bytes(), file_name=csv_file.name, key="di_dl_csv", width="stretch")


# ==========================================
# NETWORK ANALYSIS (OSM SHORTEST PATH)
# ==========================================

elif page == "Network Analysis":

    st.title("🛣️ OSM Road Network Analysis")
    st.caption(
        "Upload point locations (CSV, GeoJSON, GPKG, KML, or Shapefile), pick Indian District HQs, "
        "or enter coordinates manually to compute the shortest or fastest path over OpenStreetMap road networks."
    )

    pt_mode = st.radio(
        "Point Location Source",
        ["Upload Point File", "India District HQs", "Manual Coordinates"],
        horizontal=True,
        key="net_pt_mode",
    )

    pts_gdf = None

    if pt_mode == "Upload Point File":
        up_pts = st.file_uploader(
            "Upload point locations (CSV with lat/lon, GeoJSON, GPKG, KML, SHP, or ZIP)",
            type=["csv", "geojson", "json", "gpkg", "kml", "shp", "dbf", "shx", "prj", "zip"],
            accept_multiple_files=True,
            key="net_uploader",
        )
        if st.button("Save Point File(s)", key="net_save_pts"):
            if up_pts:
                saved_p = []
                for f in up_pts:
                    dest = network_agent.POINTS_DIR / Path(f.name).name
                    dest.write_bytes(f.getvalue())
                    saved_p.append(dest.name)
                st.success(f"Saved {len(saved_p)} file(s): {', '.join(saved_p)}")
            else:
                st.warning("Select point file(s) first.")

        avail_pt_files = network_agent.list_point_files()
        if avail_pt_files:
            pf_names = [p.name for p in avail_pt_files]
            picked_pf = st.selectbox("Select Point File", pf_names, key="net_picked_file")
            try:
                pts_gdf = network_agent.load_points_from_file(avail_pt_files[pf_names.index(picked_pf)])
                st.dataframe(pts_gdf.drop(columns=["geometry"]), width="stretch", hide_index=True)
            except Exception as err:
                st.error(str(err))
        else:
            st.info(
                "Upload a point file above (e.g. a CSV with `name,lat,lon` rows) or switch to "
                "**India District HQs** / **Manual Coordinates**."
            )

    elif pt_mode == "India District HQs":
        hqs = network_agent.list_district_hqs()
        if not hqs:
            st.warning("DISTRICT_HQ.shp not found under `shapefiles/`.")
        else:
            hq_map = {label: name for name, label in hqs}
            labels = [label for _, label in hqs]
            defaults = [lbl for lbl in labels if lbl.startswith("MEDAK ") or lbl.startswith("SANGAREDDY ")]
            if len(defaults) < 2:
                defaults = labels[:2]
            picked_labels = st.multiselect(
                "Select 2 or more District HQs in visit order (Origin → Stops → Destination)",
                options=labels,
                default=defaults,
                key="net_hq_multi",
            )
            if len(picked_labels) >= 2:
                try:
                    pts_gdf = network_agent.load_hq_points([hq_map[l] for l in picked_labels])
                    st.dataframe(pts_gdf.drop(columns=["geometry"]), width="stretch", hide_index=True)
                except Exception as err:
                    st.error(str(err))
            else:
                st.info("Select at least 2 District HQs.")

    else:
        mc1, mc2 = st.columns(2)
        with mc1:
            o_name = st.text_input("Origin Name", value="Origin", key="net_o_name")
            o_lat = st.number_input("Origin Latitude", value=17.4401, format="%.6f", key="net_o_lat")
            o_lon = st.number_input("Origin Longitude", value=78.3489, format="%.6f", key="net_o_lon")
        with mc2:
            d_name = st.text_input("Destination Name", value="Destination", key="net_d_name")
            d_lat = st.number_input("Destination Latitude", value=17.3850, format="%.6f", key="net_d_lat")
            d_lon = st.number_input("Destination Longitude", value=78.4867, format="%.6f", key="net_d_lon")
        pts_gdf = network_agent.load_points_from_coords([
            {"name": o_name, "lat": o_lat, "lon": o_lon},
            {"name": d_name, "lat": d_lat, "lon": d_lon},
        ])

    st.divider()
    oc1, oc2, oc3 = st.columns(3)
    net_type = oc1.selectbox("Network Type", ["drive", "walk", "bike", "all"], index=0, key="net_type")
    opt_choice = oc2.selectbox(
        "Optimize By",
        ["Shortest Distance (length)", "Fastest Route (travel_time)"],
        index=0,
        key="net_opt",
    )
    major_only = oc3.checkbox(
        "Major roads only (faster for wide areas)",
        value=False,
        key="net_major",
    )

    if st.button("🛣️ Find Shortest Path (OSM)", type="primary", disabled=(pts_gdf is None)):
        try:
            opt_key = "travel_time" if "travel_time" in opt_choice else "length"
            with st.spinner("Downloading OSM road network & computing shortest path..."):
                net_rep = network_agent.compute_shortest_path(
                    pts_gdf,
                    network_type=net_type,
                    optimize=opt_key,
                    major_roads_only=major_only,
                )
            st.session_state.last_network_report = net_rep
            st.success(
                f"Shortest path found: **{net_rep['total_distance_km']:.2f} km** "
                f"(est. **{net_rep['total_travel_time_min']:.1f} min**)."
            )
        except Exception as err:
            st.error(str(err))

    net_report = st.session_state.get("last_network_report") or load_json(
        OUTPUT_DIR / "NETWORK" / "NETWORK_REPORT.json"
    )
    if net_report:
        import pandas as pd
        st.divider()
        st.subheader("Shortest Path Results")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Distance", f"{net_report['total_distance_km']:.2f} km")
        m2.metric("Est. Travel Time", f"{net_report['total_travel_time_min']:.1f} min")
        m3.metric("Waypoints", net_report["waypoint_count"])
        m4.metric("Road Nodes / Edges", f"{net_report['graph_nodes']:,} / {net_report['graph_edges']:,}")

        st.caption(
            f"Mode: `{net_report['network_type']}` · Optimize: `{net_report['optimize_by']}` · "
            f"Major roads only: `{net_report['major_roads_only']}`"
        )

        # Interactive Folium map
        route_gj = Path(net_report["outputs"]["route_geojson"])
        wp_gj = Path(net_report["outputs"]["waypoints_geojson"])
        if route_gj.exists() and wp_gj.exists():
            try:
                import folium
                from streamlit_folium import st_folium
                import geopandas as gpd

                r_gdf = gpd.read_file(route_gj)
                w_gdf = gpd.read_file(wp_gj)
                center_lat = float(w_gdf["lat"].mean())
                center_lon = float(w_gdf["lon"].mean())

                basemap_choice = st.selectbox(
                    "Basemap",
                    [
                        "Esri World Imagery (Satellite)",
                        "Esri World Street Map",
                        "Esri World Topo Map",
                        "OpenStreetMap",
                    ],
                    index=0,
                    key="net_basemap",
                )

                esri_tiles = {
                    "Esri World Imagery (Satellite)": (
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                        "Tiles &copy; Esri — Source: Esri, Maxar, Earthstar Geographics",
                    ),
                    "Esri World Street Map": (
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                        "Tiles &copy; Esri — Source: Esri, HERE, Garmin, OpenStreetMap contributors",
                    ),
                    "Esri World Topo Map": (
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                        "Tiles &copy; Esri — Source: Esri, USGS, NOAA",
                    ),
                }

                m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles=None)

                # Add all basemap layers so user can switch in the map control too
                for bname, (url, attr) in esri_tiles.items():
                    folium.TileLayer(
                        tiles=url,
                        attr=attr,
                        name=bname,
                        overlay=False,
                        control=True,
                        show=(basemap_choice == bname),
                    ).add_to(m)

                folium.TileLayer(
                    tiles="OpenStreetMap",
                    name="OpenStreetMap",
                    overlay=False,
                    control=True,
                    show=(basemap_choice == "OpenStreetMap"),
                ).add_to(m)

                # Optional place labels overlay when viewing Esri Satellite Imagery
                if basemap_choice == "Esri World Imagery (Satellite)":
                    folium.TileLayer(
                        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
                        attr="Labels &copy; Esri",
                        name="Place & Boundary Labels",
                        overlay=True,
                        control=True,
                        show=True,
                    ).add_to(m)

                # Color-code each leg for clear multi-stop visibility
                leg_palette = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#FB7185"]
                for leg_id in sorted(r_gdf["leg"].unique()):
                    sub_r = r_gdf[r_gdf["leg"] == leg_id]
                    leg_color = leg_palette[(int(leg_id) - 1) % len(leg_palette)]
                    folium.GeoJson(
                        sub_r.__geo_interface__,
                        name=f"Shortest Path (Leg {int(leg_id)})",
                        style_function=lambda _, col=leg_color: {
                            "color": col,
                            "weight": 5,
                            "opacity": 0.95,
                        },
                        tooltip=f"Leg {int(leg_id)}",
                    ).add_to(m)

                wp_group = folium.FeatureGroup(name="Waypoints", show=True)
                for _, row in w_gdf.iterrows():
                    role = row["role"]
                    col = "green" if role == "origin" else ("red" if role == "destination" else "blue")
                    folium.Marker(
                        [row["lat"], row["lon"]],
                        popup=f"{row['order']}. {row['name']} ({role}) · snap {row['snap_distance_m']} m",
                        tooltip=f"{row['order']}. {row['name']}",
                        icon=folium.Icon(color=col),
                    ).add_to(wp_group)
                wp_group.add_to(m)

                folium.LayerControl(collapsed=True).add_to(m)

                b = w_gdf.total_bounds
                m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
                st.subheader("Interactive Shortest Path Map (Esri & OSM)")
                st_folium(m, width=None, height=500, returned_objects=[])
            except Exception as map_err:
                st.caption(f"Interactive map unavailable: {map_err}")

        map_png = Path(net_report["outputs"]["map_png"])
        if map_png.exists():
            st.subheader("Exported Route Map")
            st.image(str(map_png), width="stretch")

        if net_report.get("legs"):
            st.subheader("Route Legs Summary")
            st.dataframe(pd.DataFrame(net_report["legs"]), width="stretch", hide_index=True)

        seg_csv = Path(net_report["outputs"]["segments_csv"])
        if seg_csv.exists():
            st.subheader("Road Segments Breakdown")
            st.dataframe(pd.read_csv(seg_csv), width="stretch", hide_index=True)

        dl1, dl2, dl3, dl4, dl5 = st.columns(5)
        gpkg_p = Path(net_report["outputs"]["route_gpkg"])
        esri_html_p = Path(net_report["outputs"].get("esri_html", OUTPUT_DIR / "NETWORK" / "SHORTEST_PATH_ESRI_MAP.html"))
        if route_gj.exists():
            dl1.download_button("Route GeoJSON", route_gj.read_bytes(), file_name=route_gj.name, key="net_dl_gj", width="stretch")
        if gpkg_p.exists():
            dl2.download_button("Route GeoPackage", gpkg_p.read_bytes(), file_name=gpkg_p.name, key="net_dl_gpkg", width="stretch")
        if seg_csv.exists():
            dl3.download_button("Segments CSV", seg_csv.read_bytes(), file_name=seg_csv.name, key="net_dl_csv", width="stretch")
        if map_png.exists():
            dl4.download_button("Route Map PNG", map_png.read_bytes(), file_name=map_png.name, key="net_dl_png", width="stretch")
        if esri_html_p.exists():
            dl5.download_button("Esri HTML Map", esri_html_p.read_bytes(), file_name=esri_html_p.name, key="net_dl_html", width="stretch")


# ==========================================
# GEE SATELLITE DOWNLOAD
# ==========================================

elif page == "GEE Satellite Download":

    st.title("Google Earth Engine Satellite Download")

    st.write(
        "Download cloud-filtered **Sentinel-2** or **Landsat 8/9** imagery "
        "for **any district, state, or custom AOI** directly from Google Earth Engine "
        "and run clipped NDVI analysis automatically."
    )

    gee_cfg = gee_agent.load_gee_config()

    with st.expander(
        "GEE API Configuration",
        expanded=not bool(gee_cfg.get("project_id"))
    ):
        project_input = st.text_input(
            "Google Cloud Project ID (Earth Engine enabled)",
            value=gee_cfg.get("project_id", ""),
            placeholder="e.g. ee-my-geospatial-project"
        )
        key_input = st.text_input(
            "Service Account JSON Key Path (optional, relative to project root or absolute)",
            value=gee_cfg.get("service_account_key", ""),
            placeholder="e.g. agent/your-service-account.json"
        )
        c_cfg1, c_cfg2 = st.columns(2)
        if c_cfg1.button("Save & Test GEE Connection", type="primary"):
            gee_agent.save_gee_config({
                "project_id": project_input.strip(),
                "service_account_key": key_input.strip(),
            })
            with st.spinner("Testing Google Earth Engine connection..."):
                ok, msg = gee_agent.check_gee_status(
                    project_id=project_input.strip(),
                    service_account_key=key_input.strip(),
                )
            if ok:
                st.success(msg)
            else:
                st.error(msg)

        c_cfg2.caption(
            "First-time setup in terminal:\n"
            r"`.\venv\Scripts\earthengine.exe authenticate`"
        )

    st.divider()
    st.subheader("1. Choose Area of Interest (AOI)")

    aoi_source = st.radio(
        "AOI Source",
        ["India District / State", "Global Place (World)", "Custom Vector Upload"],
        horizontal=True,
        key="gee_aoi_source"
    )

    selected_aoi_gdf = None
    selected_aoi_name = None

    if aoi_source == "Global Place (World)":
        gee_gp_q = st.text_input(
            "Enter any city, county, state, or country worldwide",
            value="London",
            placeholder="e.g., London, Tokyo, Kenya, California, Paris, Nepal",
            key="gee_global_q",
        )
        if gee_gp_q.strip():
            try:
                selected_aoi_gdf, gmeta = global_aoi.resolve_global_aoi(gee_gp_q.strip())
                selected_aoi_name = gmeta["name"]
                st.caption(f"Resolved: **{gmeta['display_name']}** (`{gmeta['source']}`)")
            except Exception as gerr:
                st.error(str(gerr))
    elif aoi_source == "India District / State":
        states, all_districts, districts_by_state = (
            vector_agent.list_states_and_districts()
        )
        if not states and not all_districts:
            st.warning("No India state/district shapefiles found under `shapefiles/`.")
        else:
            g1, g2, g3 = st.columns(3)
            g_level = g1.radio("Level", ["District", "State"], horizontal=True, key="gee_lvl")
            if g_level == "District":
                st_opts = ["All States"] + sorted(districts_by_state.keys())
                st_idx = st_opts.index("TELANGANA") if "TELANGANA" in st_opts else 0
                g_state = g2.selectbox("State", st_opts, index=st_idx, key="gee_state_filt")
                d_opts = (
                    all_districts
                    if g_state == "All States"
                    else districts_by_state.get(g_state, [])
                )
                d_idx = d_opts.index("ADILABAD") if "ADILABAD" in d_opts else 0
                selected_aoi_name = g3.selectbox("District", d_opts, index=d_idx, key="gee_dist_sel")
                if selected_aoi_name:
                    selected_aoi_gdf, _ = vector_agent.load_admin_polygon(
                        selected_aoi_name, level="district"
                    )
            else:
                st_idx = states.index("TELANGANA") if "TELANGANA" in states else 0
                selected_aoi_name = g2.selectbox("State", states, index=st_idx, key="gee_state_sel")
                if selected_aoi_name:
                    selected_aoi_gdf, _ = vector_agent.load_admin_polygon(
                        selected_aoi_name, level="state"
                    )
    else:
        custom_vecs = vector_agent.list_vector_files()
        if not custom_vecs:
            st.info(
                "Upload a vector file on **Vector Analysis & AOI Clip** first."
            )
        else:
            v_names = [p.name for p in custom_vecs]
            chosen_v = st.selectbox("Select Vector AOI", v_names, key="gee_custom_vec")
            v_path = custom_vecs[v_names.index(chosen_v)]
            selected_aoi_gdf = vector_agent.read_vector_file(v_path)
            selected_aoi_name = v_path.stem

    st.subheader("2. Satellite & Export Settings")

    s1, s2, s3 = st.columns(3)
    sensor_choice = s1.selectbox(
        "Satellite Sensor",
        list(gee_agent.SENSORS.keys()),
        index=0,
        key="gee_sensor"
    )
    default_start = date.today() - timedelta(days=int(gee_cfg.get("default_lookback_days", 90)))
    start_date_val = s2.date_input("Start Date", value=default_start, key="gee_start")
    end_date_val = s3.date_input("End Date", value=date.today(), key="gee_end")

    p1, p2, p3 = st.columns(3)
    max_cloud_val = p1.slider(
        "Max Cloud Cover (%)",
        min_value=0,
        max_value=100,
        value=int(gee_cfg.get("default_max_cloud", 20)),
        key="gee_cloud"
    )
    scale_option = p2.selectbox(
        "Resolution / Delivery",
        [
            "Auto (safe direct GeoTIFF)",
            "30 m (direct download)",
            "50 m (direct download)",
            "100 m (direct download)",
            "250 m (direct download)",
            "Google Drive Export (full native res)"
        ],
        index=0,
        key="gee_scale_opt"
    )
    run_ndvi_after = p3.checkbox("Run NDVI automatically", value=True, key="gee_auto_ndvi")

    can_download = (selected_aoi_gdf is not None and bool(selected_aoi_name))
    is_drive_export = scale_option.startswith("Google Drive")

    btn_label = (
        f"Start Google Drive Export for {selected_aoi_name or 'AOI'}"
        if is_drive_export
        else f"Download {selected_aoi_name or 'AOI'} from GEE"
        + (" & Run NDVI" if run_ndvi_after else "")
    )

    if st.button(btn_label, type="primary", disabled=not can_download):
        scale_val = None
        if scale_option.startswith("30"):
            scale_val = 30
        elif scale_option.startswith("50"):
            scale_val = 50
        elif scale_option.startswith("100"):
            scale_val = 100
        elif scale_option.startswith("250"):
            scale_val = 250

        try:
            if is_drive_export:
                with st.spinner("Queuing full-resolution export to Google Drive..."):
                    exp_res = gee_agent.export_gee_to_drive(
                        selected_aoi_gdf,
                        selected_aoi_name,
                        sensor_name=sensor_choice,
                        start_date=start_date_val.isoformat(),
                        end_date=end_date_val.isoformat(),
                        max_cloud=max_cloud_val,
                        project_id=project_input.strip() or None,
                    )
                st.success(
                    f"Google Drive export started! Task ID: `{exp_res['task_id']}` "
                    f"(Folder: `{exp_res['drive_folder']}`, "
                    f"Scale: {exp_res['scale_meters']} m, "
                    f"Scenes: {exp_res['scenes_used']})."
                )
            else:
                with st.spinner(
                    f"Fetching cloud-filtered {sensor_choice} composite for {selected_aoi_name}..."
                ):
                    gee_res = gee_agent.download_gee_aoi(
                        selected_aoi_gdf,
                        selected_aoi_name,
                        sensor_name=sensor_choice,
                        start_date=start_date_val.isoformat(),
                        end_date=end_date_val.isoformat(),
                        max_cloud=max_cloud_val,
                        scale=scale_val,
                        project_id=project_input.strip() or None,
                        run_ndvi_after=run_ndvi_after,
                    )
                st.success(
                    f"Downloaded {gee_res['scenes_used']} scenes for {selected_aoi_name} "
                    f"at {gee_res['scale_meters']} m ({gee_res['file_size_mb']} MB)."
                )
        except Exception as error:
            st.error(str(error))

    gee_report = load_json(OUTPUT_DIR / "GEE" / "GEE_DOWNLOAD_REPORT.json")
    if gee_report:
        st.divider()
        st.subheader("Latest GEE Download Result")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AOI", gee_report["aoi_name"])
        m2.metric("Scenes Used", gee_report["scenes_used"])
        m3.metric("Scale", f"{gee_report['scale_meters']} m")
        m4.metric("GeoTIFF Size", f"{gee_report['file_size_mb']} MB")

        st.caption(
            f"{gee_report['sensor']} | {gee_report['date_range']['start']} → "
            f"{gee_report['date_range']['end']} | Cloud < {gee_report['max_cloud_percent']}% | "
            f"CRS: {gee_report['crs']}"
        )

        gee_tif = Path(gee_report["output_geotiff"])
        if gee_tif.exists():
            st.download_button(
                "Download GEE Multi-band GeoTIFF",
                data=gee_tif.read_bytes(),
                file_name=gee_tif.name,
                key=f"gee_dl_{gee_tif.name}"
            )

        if gee_report.get("ndvi"):
            nstats = gee_report["ndvi"]["statistics"]
            nc1, nc2, nc3 = st.columns(3)
            nc1.metric("Mean NDVI", f"{nstats['mean']:.3f}")
            nc2.metric("Vegetated (>= 0.2)", f"{nstats['vegetated_percentage']:.1f}%")
            nc3.metric(
                "Vegetated Area (km²)",
                f"{nstats['vegetated_area_km2']:.2f}"
                if nstats.get("vegetated_area_km2") is not None else "N/A"
            )
            nd_png = Path(gee_report["ndvi"]["outputs"]["quicklook_png"])
            if nd_png.exists():
                st.image(str(nd_png), width="stretch")
            import pandas as pd
            st.dataframe(pd.DataFrame(gee_report["ndvi"]["land_cover_classes"]), width="stretch")


# ==========================================
# AI CHAT
# ==========================================

elif page == "AI Chat":

    st.title("🤖 Geospatial AI Assistant")

    st.caption(
        "Powered by local Ollama (" + MODEL_NAME + ") · Attach a shapefile below or ask about any "
        "Indian district/state for NDVI, 9 spectral indices, Dynamic World LULC, vector clipping, or OSM routing."
    )

    # ------------------------------------------
    # ATTACH SHAPEFILE / VECTOR AOI IN CHAT
    # ------------------------------------------
    with st.expander(
        "📎 Attach Shapefile / Vector AOI (Optional)",
        expanded=False,
    ):
        chat_vec_uploads = st.file_uploader(
            "Upload Shapefile (.zip or .shp + .dbf/.shx/.prj/.cpg), GeoJSON, GeoPackage, or KML",
            type=[
                "zip", "shp", "dbf", "shx", "prj", "cpg",
                "geojson", "json", "gpkg", "kml",
            ],
            accept_multiple_files=True,
            key="chat_vec_uploader",
        )
        uc1, uc2, uc3 = st.columns([1.2, 1.5, 0.8])
        if uc1.button("Save & Attach", type="primary", key="chat_vec_save_btn", width="stretch"):
            if chat_vec_uploads:
                saved_v = save_uploaded_vectors(chat_vec_uploads)
                # Prefer primary vector file (.zip/.shp/.geojson/.gpkg/.kml) as active
                primary_exts = (".zip", ".shp", ".geojson", ".json", ".gpkg", ".kml")
                primaries = [n for n in saved_v if n.lower().endswith(primary_exts)]
                if primaries:
                    st.session_state.chat_active_vector = str(VECTOR_DIR / primaries[0])
                    st.success(f"Attached **{primaries[0]}** ({len(saved_v)} file(s) saved).")
                elif saved_v:
                    st.warning(
                        f"Saved sidecar file(s) ({', '.join(saved_v)}). "
                        "Also upload the matching `.shp` file or upload a single `.zip`."
                    )
                else:
                    st.warning("No supported vector files found.")
            else:
                st.warning("Choose shapefile / vector file(s) first.")

        existing_vecs = vector_agent.list_vector_files()
        existing_labels = ["None (use prompt / full scene)"] + [p.name for p in existing_vecs]
        current_active = st.session_state.get("chat_active_vector")
        cur_name = Path(current_active).name if current_active else None
        cur_idx = existing_labels.index(cur_name) if cur_name in existing_labels else 0
        picked_existing = uc2.selectbox(
            "Or pick uploaded vector",
            existing_labels,
            index=cur_idx,
            label_visibility="collapsed",
            key="chat_vec_pick",
        )
        if picked_existing != "None (use prompt / full scene)":
            st.session_state.chat_active_vector = str(VECTOR_DIR / picked_existing)

        if uc3.button("Clear", key="chat_vec_clear_btn", width="stretch"):
            st.session_state.pop("chat_active_vector", None)
            st.rerun()

    # Show active attached shapefile pill
    active_chat_vec_str = st.session_state.get("chat_active_vector")
    active_chat_vec_path = Path(active_chat_vec_str) if active_chat_vec_str else None
    if active_chat_vec_path and active_chat_vec_path.exists():
        try:
            _vinfo = vector_agent.read_vector_file(active_chat_vec_path)
            _gtypes = ", ".join(sorted(_vinfo.geometry.geom_type.dropna().unique().tolist())) or "Unknown"
            _vcrs = str(_vinfo.crs) if _vinfo.crs else "MISSING CRS"
            st.markdown(
                f'<div class="pill-row" style="margin-bottom:0.6rem;">'
                f'<span class="status-pill pill-ok">📎 Attached AOI: {active_chat_vec_path.name} '
                f'({len(_vinfo)} feature(s) · {_gtypes} · {_vcrs})</span></div>',
                unsafe_allow_html=True,
            )
        except Exception as _ve:
            st.warning(f"Attached vector `{active_chat_vec_path.name}` could not be read: {_ve}")
            active_chat_vec_path = None
    else:
        active_chat_vec_path = None

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if not st.session_state.chat_history:
        st.markdown("**Try a quick command:**")
        qc1, qc2, qc3, qc4 = st.columns(4)
        if qc1.button("🌿 NDVI of Adilabad", use_container_width=True):
            st.session_state.queued_prompt = "NDVI of Adilabad"
        if qc2.button("🗺️ LULC of Adilabad", use_container_width=True):
            st.session_state.queued_prompt = "LULC stats of Adilabad"
        if qc3.button("📊 All Indices: Adilabad", use_container_width=True):
            st.session_state.queued_prompt = "All spectral indices for Adilabad"
        if qc4.button("📋 Summarize Reports", use_container_width=True):
            st.session_state.queued_prompt = "Summarize my satellite dataset and latest reports."

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            img_path = message.get("image")
            if img_path and Path(img_path).exists():
                st.image(img_path, width="stretch")

    chat_input_val = st.chat_input(
        "Ask about your satellite data, 'NDVI of Adilabad', or 'all spectral indices'..."
    )
    prompt = st.session_state.pop("queued_prompt", None) or chat_input_val

    if prompt:

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        ndvi_image_to_show = None
        extra_context = {}

        with st.chat_message("assistant"):

            aoi_match = vector_agent.extract_aoi_from_prompt(prompt)
            if aoi_match is None and active_chat_vec_path is None:
                _gp = global_aoi.extract_global_place_from_prompt(prompt)
                if _gp:
                    aoi_match = {
                        "level": "global",
                        "name": _gp,
                        "state": "Global",
                        "match_type": "global_search",
                    }

            if lulc_agent.extract_lulc_request(prompt):
                try:
                    if aoi_match is not None:
                        lulc_gdf, _ = vector_agent.load_admin_polygon(
                            aoi_match["name"], level=aoi_match["level"]
                        )
                        lulc_name = aoi_match["name"]
                    elif active_chat_vec_path is not None:
                        lulc_gdf = vector_agent.read_vector_file(active_chat_vec_path)
                        lulc_name = active_chat_vec_path.stem
                    else:
                        cvecs = vector_agent.list_vector_files()
                        if not cvecs:
                            raise ValueError(
                                "Specify an Indian district/state (e.g., 'LULC stats of Adilabad') "
                                "or attach a shapefile above."
                            )
                        lulc_gdf = vector_agent.read_vector_file(cvecs[0])
                        lulc_name = cvecs[0].stem

                    with st.spinner(
                        f"Clipping Dynamic World V1 LULC and computing area stats for {lulc_name}..."
                    ):
                        lulc_res = lulc_agent.run_lulc_analysis(lulc_gdf, lulc_name)

                    extra_context["DYNAMIC_WORLD_LULC_RESULT"] = lulc_res

                    m1, m2, m3 = st.columns(3)
                    m1.metric("AOI", lulc_res["aoi_name"])
                    m2.metric("Dominant Class", f"{lulc_res['dominant_class']} ({lulc_res['dominant_percentage']:.1f}%)")
                    m3.metric("Total Area", f"{lulc_res['total_area_km2']:,.1f} km²")

                    lulc_png = Path(lulc_res["outputs"]["quicklook_png"])
                    if lulc_png.exists():
                        ndvi_image_to_show = str(lulc_png)
                        st.image(ndvi_image_to_show, width="stretch")

                    import pandas as pd
                    df_l = pd.DataFrame(lulc_res["classes"])
                    st.dataframe(
                        df_l[["class_id", "class_name", "area_km2", "area_ha", "percentage"]],
                        width="stretch",
                        hide_index=True,
                    )
                except Exception as lulc_err:
                    err_msg = f"Dynamic World LULC analysis failed: {lulc_err}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
                    st.stop()

            elif is_spectral_index_action_request(prompt):
                req_indices, wants_all = spectral_indices.extract_indices_from_prompt(prompt)
                try:
                    aoi_gdf_si = None
                    si_tag = "LISS3_SCENE"
                    si_raster = None

                    if aoi_match is not None:
                        aoi_gdf_si, _ = vector_agent.load_admin_polygon(
                            aoi_match["name"], level=aoi_match["level"]
                        )
                        si_tag = aoi_match["name"]
                    elif active_chat_vec_path is not None:
                        aoi_gdf_si = vector_agent.read_vector_file(active_chat_vec_path)
                        si_tag = active_chat_vec_path.stem

                    if aoi_gdf_si is not None:
                        # Check if local bands cover AOI & satisfy required bands
                        local_sources = spectral_indices.get_available_band_sources(None)
                        local_supported = spectral_indices.available_indices_for_bands(local_sources.keys())
                        needs_gee_bands = any(i not in local_supported for i in req_indices)

                        overlaps_local = False
                        if "RED" in local_sources and aoi_gdf_si.crs is not None:
                            r_poly, r_crs, *_ = vector_agent._get_raster_bounds_polygon(local_sources["RED"][0])
                            overlaps_local = bool(aoi_gdf_si.to_crs(r_crs).geometry.union_all().intersects(r_poly))

                        if (not overlaps_local or needs_gee_bands) and gee_agent.load_gee_config().get("project_id", "").strip():
                            st.info(
                                f"Fetching 6-band Sentinel-2 imagery (BLUE–SWIR2) from Google Earth Engine "
                                f"for **{si_tag}**..."
                            )
                            with st.spinner(f"Downloading {si_tag} from GEE..."):
                                gee_si = gee_agent.download_gee_aoi(
                                    aoi_gdf_si, si_tag, run_ndvi_after=False
                                )
                            si_raster = Path(gee_si["output_geotiff"])

                    with st.spinner(
                        f"Computing {', '.join(req_indices)} for {si_tag}..."
                    ):
                        si_res = spectral_indices.compute_multiple_indices(
                            index_names=req_indices,
                            raster_path=si_raster,
                            aoi_gdf=aoi_gdf_si,
                            tag_name=si_tag,
                        )
                    extra_context["SPECTRAL_INDICES_RESULT"] = {
                        "tag": si_res["tag"],
                        "available_bands": si_res["available_bands"],
                        "summary": si_res["summary_rows"],
                        "skipped": si_res["skipped"],
                    }
                    import pandas as pd
                    if si_res["summary_rows"]:
                        st.dataframe(pd.DataFrame(si_res["summary_rows"]), width="stretch", hide_index=True)
                    for idx_name, rep in si_res["computed"].items():
                        png_p = Path(rep["outputs"]["quicklook_png"])
                        if png_p.exists():
                            ndvi_image_to_show = str(png_p)
                            st.image(ndvi_image_to_show, caption=f"{idx_name} — {si_tag}", width="stretch")
                    for sk_i, sk_r in si_res["skipped"].items():
                        st.warning(f"Skipped {sk_i}: {sk_r}")

                except Exception as si_err:
                    err_msg = f"Spectral index analysis failed: {si_err}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
                    st.stop()

            elif is_ndvi_action_request(prompt) and aoi_match is not None:
                try:
                    with st.spinner(
                        f"Extracting {aoi_match['name']} ({aoi_match['level']}) AOI, "
                        "checking overlap, clipping, and computing NDVI..."
                    ):
                        aoi_result = vector_agent.run_aoi_ndvi(
                            aoi_match["name"], level=aoi_match["level"]
                        )

                    extra_context["AOI_NDVI_RESULT"] = aoi_result
                    ai_info = aoi_result["aoi"]

                    if aoi_result["status"] == "SUCCESS":
                        nstats = aoi_result["ndvi"]["statistics"]
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("AOI", ai_info["name"])
                        c2.metric("Overlap", f"{ai_info['overlap_percentage']:.1f}%")
                        c3.metric("Mean NDVI", f"{nstats['mean']:.3f}")
                        c4.metric("Vegetated (>= 0.2)", f"{nstats['vegetated_percentage']:.1f}%")

                        nd_png = Path(aoi_result["ndvi"]["outputs"]["quicklook_png"])
                        if nd_png.exists():
                            ndvi_image_to_show = str(nd_png)
                            st.image(ndvi_image_to_show, width="stretch")

                        import pandas as pd
                        st.dataframe(
                            pd.DataFrame(aoi_result["ndvi"]["land_cover_classes"]),
                            width="stretch"
                        )
                    else:
                        # Automatically fall back to GEE if configured!
                        gee_proj = gee_agent.load_gee_config().get("project_id", "").strip()
                        if gee_proj:
                            try:
                                st.info(
                                    f"**{ai_info['name']}** is outside the local LISS-3 scene. "
                                    "Downloading cloud-free Sentinel-2 imagery from Google Earth Engine..."
                                )
                                aoi_gdf_gee, _ = vector_agent.load_admin_polygon(
                                    aoi_match["name"], level=aoi_match["level"]
                                )
                                with st.spinner(
                                    f"Fetching GEE Sentinel-2 imagery for {ai_info['name']} and running NDVI..."
                                ):
                                    gee_res = gee_agent.download_gee_aoi(
                                        aoi_gdf_gee,
                                        ai_info["name"],
                                        project_id=gee_proj,
                                        run_ndvi_after=True,
                                    )
                                extra_context["GEE_NDVI_RESULT"] = gee_res
                                nstats = gee_res["ndvi"]["statistics"]
                                c1, c2, c3, c4 = st.columns(4)
                                c1.metric("AOI (GEE)", ai_info["name"])
                                c2.metric("Scale", f"{gee_res['scale_meters']} m")
                                c3.metric("Mean NDVI", f"{nstats['mean']:.3f}")
                                c4.metric("Vegetated (>= 0.2)", f"{nstats['vegetated_percentage']:.1f}%")
                                nd_png = Path(gee_res["ndvi"]["outputs"]["quicklook_png"])
                                if nd_png.exists():
                                    ndvi_image_to_show = str(nd_png)
                                    st.image(ndvi_image_to_show, width="stretch")
                                import pandas as pd
                                st.dataframe(
                                    pd.DataFrame(gee_res["ndvi"]["land_cover_classes"]),
                                    width="stretch"
                                )
                            except Exception as gee_err:
                                err_msg = (
                                    f"**{ai_info['name']}** is outside the local LISS-3 scene, "
                                    f"and GEE fallback failed: {gee_err}"
                                )
                                st.error(err_msg)
                                st.session_state.chat_history.append(
                                    {"role": "assistant", "content": err_msg}
                                )
                                st.stop()
                        else:
                            warn_msg = (
                                f"**{ai_info['name']} ({ai_info['state']})** does not overlap "
                                f"the currently loaded satellite scene.\n\n"
                                f"- **{ai_info['name']} area:** {ai_info['total_area_km2']:.2f} km² "
                                f"({ai_info['total_area_ha']:.1f} ha)\n"
                                f"- **{ai_info['name']} bounds (WGS84):** `{ai_info['aoi_bounds_wgs84']}`\n"
                                f"- **Loaded satellite scene bounds (WGS84):** `{ai_info['raster_bounds_wgs84']}`\n\n"
                                "To download satellite imagery automatically for **any** area, "
                                "enter your GCP Project ID on the **GEE Satellite Download** page.\n\n"
                                "**Districts overlapping the current local scene:** "
                                + ", ".join(aoi_result.get("overlapping_districts", []))
                            )
                            st.warning(warn_msg)
                            ov_map = Path(ai_info["overview_map"])
                            if ov_map.exists():
                                ndvi_image_to_show = str(ov_map)
                                st.image(ndvi_image_to_show, width="stretch")
                            st.session_state.chat_history.append(
                                {
                                    "role": "assistant",
                                    "content": warn_msg,
                                    "image": ndvi_image_to_show,
                                }
                            )
                            st.stop()

                except Exception as aoi_error:
                    err_msg = f"AOI NDVI analysis failed: {aoi_error}"
                    st.error(err_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": err_msg}
                    )
                    st.stop()

            elif is_ndvi_action_request(prompt) and aoi_match is None and active_chat_vec_path is not None:
                try:
                    chat_gdf = vector_agent.read_vector_file(active_chat_vec_path)
                    chat_tag = active_chat_vec_path.stem
                    local_sources = spectral_indices.get_available_band_sources(None)
                    overlaps_local = False
                    if "RED" in local_sources and chat_gdf.crs is not None:
                        r_poly, r_crs, *_ = vector_agent._get_raster_bounds_polygon(local_sources["RED"][0])
                        overlaps_local = bool(chat_gdf.to_crs(r_crs).geometry.union_all().intersects(r_poly))

                    if overlaps_local:
                        with st.spinner(f"Clipping local LISS-3 to {chat_tag} and computing NDVI..."):
                            nd_res = ndvi_analyzer.compute_ndvi_for_aoi(chat_gdf, aoi_name=chat_tag)
                        extra_context["AOI_NDVI_RESULT"] = nd_res
                        nstats = nd_res["statistics"]
                        nd_png = Path(nd_res["outputs"]["quicklook_png"])
                    elif gee_agent.load_gee_config().get("project_id", "").strip():
                        st.info(
                            f"**{chat_tag}** is outside the local LISS-3 scene. "
                            "Downloading cloud-free Sentinel-2 imagery from Google Earth Engine..."
                        )
                        with st.spinner(f"Fetching GEE Sentinel-2 imagery for {chat_tag} and computing NDVI..."):
                            gee_res = gee_agent.download_gee_aoi(chat_gdf, chat_tag, run_ndvi_after=True)
                        extra_context["GEE_NDVI_RESULT"] = gee_res
                        nstats = gee_res["ndvi"]["statistics"]
                        nd_png = Path(gee_res["ndvi"]["outputs"]["quicklook_png"])
                    else:
                        raise ValueError(
                            f"'{chat_tag}' is outside the local LISS-3 scene and GEE is not configured."
                        )

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Attached AOI", chat_tag)
                    c2.metric("Mean NDVI", f"{nstats['mean']:.3f}")
                    c3.metric("Vegetated (>= 0.2)", f"{nstats['vegetated_percentage']:.1f}%")
                    if nd_png.exists():
                        ndvi_image_to_show = str(nd_png)
                        st.image(ndvi_image_to_show, width="stretch")
                except Exception as ndvi_err:
                    err_msg = f"NDVI analysis on attached shapefile failed: {ndvi_err}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
                    st.stop()

            elif is_ndvi_action_request(prompt):
                try:
                    with st.spinner("Running NDVI analysis on your GeoTIFF data..."):
                        ndvi_result = ndvi_analyzer.run_ndvi()

                    stats = ndvi_result["statistics"]
                    ndvi_png = Path(ndvi_result["outputs"]["quicklook_png"])
                    if ndvi_png.exists():
                        ndvi_image_to_show = str(ndvi_png)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Mean NDVI", f"{stats['mean']:.3f}")
                    c2.metric("Vegetated (>= 0.2)", f"{stats['vegetated_percentage']:.1f}%")
                    c3.metric(
                        "Vegetated Area (km²)",
                        f"{stats['vegetated_area_km2']:.2f}"
                        if stats.get("vegetated_area_km2") is not None else "N/A"
                    )
                    if ndvi_image_to_show:
                        st.image(ndvi_image_to_show, width="stretch")

                except Exception as ndvi_error:
                    err_msg = (
                        f"NDVI analysis could not be completed: {ndvi_error}\n\n"
                        "Upload RED and NIR GeoTIFF files (or a multiband GeoTIFF) "
                        "and select them on the **NDVI Analysis** page."
                    )
                    st.error(err_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": err_msg}
                    )
                    st.stop()

            elif re.search(r"\b(shortest\s+path|route|routing|osm|road\s+network)\b", prompt.lower()) and active_chat_vec_path is not None:
                try:
                    pts_gdf = network_agent.load_points_from_file(active_chat_vec_path)
                    net_type = "walk" if "walk" in prompt.lower() else ("bike" if "bike" in prompt.lower() else "drive")
                    opt = "travel_time" if "fastest" in prompt.lower() or "travel time" in prompt.lower() else "length"
                    with st.spinner(f"Finding shortest OSM {net_type} path for {active_chat_vec_path.name}..."):
                        net_res = network_agent.compute_shortest_path(pts_gdf, network_type=net_type, optimize=opt)
                    extra_context["NETWORK_RESULT"] = net_res
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Distance", f"{net_res['total_distance_km']:.2f} km")
                    c2.metric("Est. Travel Time", f"{net_res['total_travel_time_min']:.1f} min")
                    c3.metric("Waypoints", net_res["waypoint_count"])
                    map_p = Path(net_res["outputs"]["map_png"])
                    if map_p.exists():
                        ndvi_image_to_show = str(map_p)
                        st.image(ndvi_image_to_show, width="stretch")
                except Exception as net_err:
                    err_msg = f"Network analysis failed: {net_err}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
                    st.stop()

            elif is_vector_action_request(prompt):
                try:
                    with st.spinner("Running vector analysis and clipping AOI..."):
                        vec_result = vector_agent.run_vector_analysis(
                            vector_path=active_chat_vec_path
                        )

                    vs = vec_result["summary"]
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Features", vs["feature_count_valid"])
                    c2.metric(
                        "Area (km²)",
                        f"{vs['total_area_km2']:.2f}"
                        if vs.get("total_area_km2") is not None else "N/A"
                    )
                    c3.metric(
                        "Overlap",
                        f"{vs['overlap_percentage']:.1f}%"
                        if vs.get("overlap_percentage") is not None else "—"
                    )
                    clipped_r = vec_result.get("clipped_raster")
                    preview_candidate = (
                        clipped_r["quicklook_png"]
                        if clipped_r and Path(clipped_r["quicklook_png"]).exists()
                        else vec_result["overview_map"]
                    )
                    if Path(preview_candidate).exists():
                        ndvi_image_to_show = str(preview_candidate)
                        st.image(ndvi_image_to_show, width="stretch")

                except Exception as vec_error:
                    err_msg = (
                        f"Vector analysis could not be completed: {vec_error}\n\n"
                        "Upload a Shapefile (`.zip`/`.shp`), GeoJSON, GeoPackage, or KML "
                        "on the **Vector Analysis & AOI Clip** page."
                    )
                    st.error(err_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": err_msg}
                    )
                    st.stop()

            reports = {}

            report_paths = [
                OUTPUT_DIR / "LISS3_INSPECTION.json",
                OUTPUT_DIR / "LISS3_QUALITY_REPORT.json",
                OUTPUT_DIR / "LISS3_BAND_INVENTORY.json",
                OUTPUT_DIR / "PREPROCESSED" /
                "PREPROCESSING_REPORT.json",
                OUTPUT_DIR / "NDVI" / "NDVI_REPORT.json",
                OUTPUT_DIR / "VECTOR" / "VECTOR_ANALYSIS_REPORT.json",
                OUTPUT_DIR / "GEE" / "GEE_DOWNLOAD_REPORT.json"
            ]

            for path in report_paths:

                data = load_json(path)

                if data:
                    reports[path.name] = data

            if extra_context:
                reports.update(extra_context)

            try:

                with st.spinner("Thinking..."):

                    response = workflow_executor.get_ollama_client().chat(
                        model=MODEL_NAME,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a geospatial remote "
                                    "sensing expert. Use supplied "
                                    "reports as evidence. Do not "
                                    "invent satellite information. "
                                    "If NDVI_REPORT.json was just generated, "
                                    "summarize the key NDVI findings clearly "
                                    "using the reported numbers."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    "Available data reports:\n"
                                    + json.dumps(
                                        reports,
                                        default=str
                                    )
                                    + "\n\nQuestion:\n"
                                    + prompt
                                )
                            }
                        ]
                    )

                    answer = (
                        response["message"]["content"]
                    )

                    st.markdown(answer)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "image": ndvi_image_to_show
                    }
                )

            except Exception as error:

                st.error(
                    f"Ollama connection error: {error}"
                )
                if ndvi_image_to_show:
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": "NDVI analysis completed (summary unavailable due to Ollama error).",
                            "image": ndvi_image_to_show
                        }
                    )


# ==========================================
# WORKFLOW EXECUTION
# ==========================================

elif page == "Workflow Execution":

    st.title("Autonomous Workflow Execution")

    st.write(
        "Ask the AI to plan a satellite data processing workflow."
    )

    task = st.text_area(
        "Describe your task",
        placeholder=(
            "Inspect my LISS-3 data, assess quality "
            "and identify spectral bands."
        )
    )

    if st.button("Generate AI Workflow Plan"):

        if not task.strip():

            st.warning("Enter a task first.")

        else:

            try:

                with st.spinner("Planning workflow..."):

                    plan = workflow_executor.generate_plan(
                        task
                    )

                    workflow_executor.validate_plan(plan)

                    workflow_executor.check_inputs(
                        plan["operations"]
                    )

                st.session_state.workflow_plan = plan
                st.session_state.workflow_task = task

                st.success("Workflow plan generated.")

            except Exception as error:

                st.error(str(error))

    plan = st.session_state.get(
        "workflow_plan"
    )

    if plan:

        st.subheader("Proposed Workflow")

        st.json(plan)

        st.warning(
            "Review the proposed operations before execution."
        )

        if st.button(
            "Approve and Execute Workflow",
            type="primary"
        ):

            results = []

            try:

                workflow_executor.validate_plan(plan)

                workflow_executor.check_inputs(
                    plan["operations"]
                )

                progress = st.progress(0)

                for index, operation in enumerate(
                    plan["operations"]
                ):

                    st.write(
                        f"Executing: {operation}"
                    )

                    result = (
                        workflow_executor.execute_operation(
                            operation
                        )
                    )

                    results.append({
                        "operation": operation,
                        "status": result
                    })

                    progress.progress(
                        (index + 1) / len(plan["operations"])
                    )

                workflow_executor.save_execution_report(
                    st.session_state.workflow_task,
                    plan,
                    results,
                    "SUCCESS"
                )

                st.success(
                    "Workflow executed successfully."
                )

                st.json(results)

                st.session_state.pop(
                    "workflow_plan", None
                )

            except Exception as error:

                workflow_executor.save_execution_report(
                    st.session_state.workflow_task,
                    plan,
                    results,
                    "FAILED"
                )

                st.error(str(error))


# ==========================================
# RESULTS AND REPORTS
# ==========================================

elif page == "Results and Reports":

    st.title("📁 Processing Results & Reports")
    st.caption("Browse and download all generated rasters, maps, CSV summaries, and JSON reports.")

    def _collect_dir(subdir, pattern="*"):
        d = OUTPUT_DIR / subdir
        if not d.exists():
            return []
        return sorted([p for p in d.glob(pattern) if p.is_file()])

    def _format_size(num_bytes):
        if num_bytes >= 1024 * 1024:
            return f"{num_bytes / (1024 * 1024):.2f} MB"
        return f"{num_bytes / 1024:.1f} KB"

    categories = {
        "Inspection & QA": [
            p for p in [
                OUTPUT_DIR / "LISS3_INSPECTION.csv",
                OUTPUT_DIR / "LISS3_INSPECTION.json",
                OUTPUT_DIR / "LISS3_QUALITY_REPORT.csv",
                OUTPUT_DIR / "LISS3_QUALITY_REPORT.json",
                OUTPUT_DIR / "LISS3_BAND_INVENTORY.csv",
                OUTPUT_DIR / "LISS3_BAND_INVENTORY.json",
                OUTPUT_DIR / "AI_WORKFLOW_PLAN.md",
                OUTPUT_DIR / "EXECUTION_REPORT.json",
            ] if p.exists()
        ],
        "Preprocessing": _collect_dir("PREPROCESSED"),
        "NDVI": _collect_dir("NDVI"),
        "Spectral Indices": _collect_dir("INDICES"),
        "Dynamic World LULC": _collect_dir("LULC"),
        "Foundation Models": _collect_dir("FOUNDATION_MODELS"),
        "Decision Intelligence": _collect_dir("DECISION"),
        "Sentinel-1 SAR": _collect_dir("SAR"),
        "Index Change": _collect_dir("INDEX_CHANGE"),
        "OSM POIs": _collect_dir("POI"),
        "GeoIntegrity": _collect_dir("GEOINTEGRITY"),
        "Network Analysis": _collect_dir("NETWORK"),
        "Climate & Terrain": _collect_dir("CLIMATE_TERRAIN"),
        "Vector & AOI": _collect_dir("VECTOR"),
        "GEE Downloads": _collect_dir("GEE"),
        "Multi-Agent": _collect_dir("MULTI_AGENT"),
    }

    all_files = []
    for flist in categories.values():
        for p in flist:
            if p not in all_files:
                all_files.append(p)

    if not all_files:
        st.info("No reports available yet.")
    else:
        tab_names = [f"All ({len(all_files)})"] + [
            f"{k} ({len(v)})" for k, v in categories.items()
        ]
        tabs = st.tabs(tab_names)

        def _render_file_grid(paths, prefix):
            if not paths:
                st.caption("No files in this category yet.")
                return
            cols = st.columns(2)
            for idx, path in enumerate(paths):
                rel = path.relative_to(OUTPUT_DIR)
                size_str = _format_size(path.stat().st_size)
                with cols[idx % 2]:
                    st.markdown(
                        f"""
                        <div class="file-card">
                            <div class="file-card-name">📄 {path.name}</div>
                            <div class="file-card-meta">{rel} · {size_str}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.download_button(
                        f"Download {path.name}",
                        data=path.read_bytes(),
                        file_name=path.name,
                        key=f"{prefix}_{rel}",
                        use_container_width=True
                    )

        with tabs[0]:
            _render_file_grid(all_files, "all")
        for tab, (cat_name, cat_files) in zip(tabs[1:], categories.items()):
            with tab:
                _render_file_grid(cat_files, cat_name.replace(" ", "_"))


# ==========================================
# FASTSAM-S DIGITIZER (GPU / BASEMAP)
# ==========================================

elif page == "FastSAM-s Digitizer":

    st.title("FastSAM-s Digitizer")
    st.caption("Extract georeferenced polygons from satellite basemaps or local GeoTIFFs using FastSAM-s on CUDA.")

    mode = st.radio(
        "Imagery Source",
        ["Satellite Basemap (Esri / OSM)", "Local GeoTIFF"],
        horizontal=True,
    )

    c1, c2, c3 = st.columns(3)
    if mode == "Satellite Basemap (Esri / OSM)":
        basemap_choice = c1.selectbox("Basemap", ["esri_imagery", "osm"], index=0)
        zoom = c2.slider("Zoom Level", min_value=14, max_value=18, value=17)
        aoi_label = c3.text_input("Label", value="HYDERABAD_BASEMAP")
        ll1, ll2, ll3 = st.columns(3)
        lat = ll1.number_input("Center Latitude", value=17.4239, format="%.5f")
        lon = ll2.number_input("Center Longitude", value=78.4738, format="%.5f")
        min_area = ll3.number_input("Min Polygon Area (m²)", min_value=5.0, value=25.0, step=5.0)
        selected_raster = None
        use_bm = True
    else:
        tifs = get_raster_files() + sorted((OUTPUT_DIR / "GEE").glob("*.tif")) if (OUTPUT_DIR / "GEE").exists() else get_raster_files()
        selected_raster = c1.selectbox("GeoTIFF", [str(p) for p in tifs] if tifs else ["No GeoTIFF found"])
        aoi_label = c2.text_input("Label", value="SCENE_DIGITIZE")
        min_area = c3.number_input("Min Polygon Area (m²)", min_value=5.0, value=25.0, step=5.0)
        basemap_choice, zoom, lat, lon = "esri_imagery", 17, None, None
        use_bm = False

    if st.button("Run FastSAM-s Digitization", type="primary", use_container_width=True):
        with st.spinner("Running FastSAM-s segmentation & polygonizing..."):
            try:
                rep = geoagent.GeoAgent().digitize(
                    aoi_name=aoi_label,
                    raster_path=None if (use_bm or not selected_raster or selected_raster == "No GeoTIFF found") else selected_raster,
                    use_basemap=use_bm,
                    basemap=basemap_choice,
                    zoom=zoom,
                    center_lat=lat,
                    center_lon=lon,
                    min_area_m2=float(min_area),
                )
                st.session_state["last_fastsam_rep"] = rep
            except Exception as err:
                st.error(f"Digitization failed: {err}")

    rep = st.session_state.get("last_fastsam_rep")
    if rep:
        m1, m2, m3 = st.columns(3)
        m1.metric("Polygons Extracted", rep["polygon_count"])
        m2.metric("Total Area (km²)", f"{rep['total_area_km2']:.4f}")
        m3.metric("Compute Device", rep["device"])

        png_p = Path(rep["outputs"]["quicklook_png"])
        if png_p.exists():
            st.image(str(png_p), caption="Input Imagery vs. Classified FastSAM-s Polygons", use_container_width=True)

        if rep.get("class_breakdown"):
            st.subheader("Auto-Classified Feature Breakdown")
            st.dataframe(
                [
                    {"Class": k, "Polygons": v["count"], "Area (km²)": v["area_km2"]}
                    for k, v in rep["class_breakdown"].items()
                ],
                use_container_width=True,
                hide_index=True,
            )

        d1, d2 = st.columns(2)
        gj_p = Path(rep["outputs"]["geojson"])
        gk_p = Path(rep["outputs"]["gpkg"])
        if gj_p.exists():
            d1.download_button("Download GeoJSON", gj_p.read_bytes(), file_name=gj_p.name, use_container_width=True)
        if gk_p.exists():
            d2.download_button("Download GeoPackage", gk_p.read_bytes(), file_name=gk_p.name, use_container_width=True)
