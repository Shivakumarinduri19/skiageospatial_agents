# GeoSpatial AI Agent

A **local-first, GPU-accelerated 8-Agent Geospatial Intelligence & Digitization Platform** connecting **Google Earth Engine**, **Geospatial Foundation Models** (AlphaEarth & Open Buildings 2.5D), **FastSAM-s GPU Basemap/GeoTIFF Digitizer**, **All-Weather Sentinel-1 SAR**, **OSM Routing/POIs**, and **Spatial Decision Intelligence** to **Streamlit**, **QGIS (3.44 & 4.0)**, and **Claude (MCP)**.

---

## 30-Second Quickstart

### 1. Python SDK (`GeoAgent`)
```python
from agent import GeoAgent

ga = GeoAgent()
print(ga.health())

# Natural-language multi-agent analysis
res = ga.ask("Where should we build a new hospital in Adilabad?")

# Direct 5-domain Spatial Decision Intelligence
decision = ga.decide("HYDERABAD", domain="flood_priority")
print(decision["recommended_actions"])

# FastSAM-s GPU digitization on Esri satellite basemap
dig = ga.digitize("HYDERABAD_BASEMAP", use_basemap=True, center_lat=17.4239, center_lon=78.4738, zoom=17)
print(dig["polygon_count"], dig["outputs"]["geojson"])
```

### 2. Streamlit Web App (`http://localhost:8501`)
```powershell
.\venv\Scripts\python.exe -m streamlit run agent\app.py --server.headless true --server.port 8501
```

### 3. QGIS Plugin & Local API (`http://127.0.0.1:8765`)
1. Start the local QGIS API server (or double-click `start_qgis_api.bat`):
   ```powershell
   .\venv\Scripts\python.exe agent\api_server.py
   ```
2. In QGIS: **Plugins → Manage and Install Plugins → Install from ZIP** → `qgis_plugin\geospatial_ai_agent.zip`.
3. Available endpoints: `GET /health`, `GET /aois`, `GET /history`, `POST /plan`, `POST /run`, `POST /digitize`.

### 4. Claude Desktop & Claude Code (MCP Server)
**Claude Desktop** (`Settings → Developer → Edit Config` → `claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "geospatial-ai-agent": {
      "command": "D:\\GEOSPATIAL_AI_AGENT\\venv\\Scripts\\python.exe",
      "args": ["D:\\GEOSPATIAL_AI_AGENT\\agent\\mcp_server.py"],
      "env": { "PYTHONPATH": "D:\\GEOSPATIAL_AI_AGENT" }
    }
  }
}
```
- Restart Claude Desktop (`Stop-Process -Name Claude -Force`, then reopen).
- **Claude Code:** `.mcp.json` is already in the repo root — run `claude` in `d:\GEOSPATIAL_AI_AGENT` and approve `geospatial-ai-agent` (`/mcp` to verify).
- Exposed MCP tools: `geoagent_health`, `list_admin_aois`, `geoagent_history`, `geoagent_ask`, `geoagent_decide`, `fastsam_digitize` (with inline PNG maps).

---

## Simple Codebase Map (`agent/`)

### Entry Points & Shared Utilities
| File | Role |
|---|---|
| `geoagent.py` | **Single unified entry point** (`GeoAgent.health`, `.plan`, `.ask`, `.decide`, `.digitize`, `.list_aois`, `.history`) |
| `app.py` | Light Glassy Streamlit Command Center (19 pages incl. FastSAM-s Digitizer, Decision Intelligence, AI Chat) |
| `api_server.py` | Starlette/Uvicorn HTTP bridge (`127.0.0.1:8765`) for the QGIS plugin |
| `mcp_server.py` | Model Context Protocol (MCP) stdio server for Claude Desktop & Claude Code |
| `utils.py` | Shared helpers (`safe_name`, `inject_ssl`, lock-safe GeoJSON/vector writes, `resolve_aoi`) |

### 8-Agent Closed-Loop Core
| File | Agent Role |
|---|---|
| `multi_agent.py` | Orchestrator — parallel evidence execution, Critic retry loop, SHA-256 provenance |
| `memory_agent.py` | SQLite run history & historical metric deltas (`outputs/agent_memory.db`) |
| `planning_agent.py` | Goal parser, AOI/band check, 22-tool registry & `qwen3:4b` rationale |
| `geospatial_agent.py` | Executes the 22 geospatial, climate, GFM, SAR, routing, digitizer, and decision tools |
| `critic_agent.py` | Programmatic QA checks (`Water=0` / `Cluster 0` preservation, bounds, scale caveats) |
| `scientific_integrity_engine.py` | 8-dimension verification ($S = \sum w_i C_i$), critical overrides, DAG error tracing & recovery |
| `visual_reasoning_agent.py` | Multimodal map inspection via local vision LLM (`qwen3.5:4b`) |
| `report_agent.py` | Exports JSON, Markdown, and printable HTML Executive Reports |

### Domain, Foundation-Model & Earth Observation Engines
| File | Capability |
|---|---|
| `decision_agent.py` | **5-Domain Spatial Decision Intelligence** (`facility_siting`, `flood_priority`, `urban_growth_targeting`, `agri_drought`, `forest_fire_risk`) + OSRM drive times & ±15% sensitivity robustness |
| `fastsam_agent.py` | **FastSAM-s GPU Digitizer** (CUDA / CPU) for Esri/OSM basemaps & GeoTIFFs → GeoJSON/GPKG/PNG |
| `foundation_model_agent.py` | **AlphaEarth Foundations** (64-dim change & K-Means) + **Open Buildings 2.5D** (Temporal V1 + V3 height-joined GeoJSON) |
| `sar_agent.py` | All-weather **Sentinel-1 SAR** (`VV` dB) flood & surface water mapping |
| `climate_terrain_agent.py` | **SRTM 30 m DEM**, **CHIRPS Rainfall**, and **ERA5-Land Temperature** |
| `lulc_agent.py` | **Dynamic World V1 (10 m)** mode composite + water-safe export |
| `index_change_agent.py` | Lossless `float32` bi-temporal `ΔNDVI`, `ΔNDBI`, `ΔNDWI`, and USGS `dNBR` |
| `poi_agent.py` | Fast **OSM Nominatim / Overpass** POI search (hospitals, schools, shelters, etc.) |
| `network_agent.py` | **OSRM / OSMnx** shortest/fastest road routing + Esri interactive HTML maps |
| `gee_agent.py` | 6-band **Sentinel-2 SR** & **Landsat 8/9 L2** cloud-filtered downloader |
| `vector_agent.py` & `global_aoi.py` | India state/district shapefiles (820 polygons / 789 unique) + global OSM/GAUL fallback |
| `ndvi_analyzer.py` & `spectral_indices.py` | Full-scene/AOI-clipped NDVI & 9 spectral indices with reflectance auto-scaling |
| `data_inspector.py`, `quality_assessor.py`, `band_identifier.py`, `preprocessor.py` | Local Resourcesat-2 LISS-3 QA, band mapping & False Colour stacking |
| `independent_validation.py` | Independent **ESA WorldCover v200** cross-validation & Cohen's $\kappa$ |
| `workflow_executor.py` & `ai_brain.py` | Proxy-bypassed local Ollama client (`trust_env=False`) |

---

## Key Folders
- `qgis_plugin/` — Cross-version QGIS 3.44 (PyQt5) & 4.0 (PyQt6) dock plugin (`v1.1.0`)
- `data/` & `shapefiles/` — Local LISS-3 GeoTIFFs, vector uploads, and India admin boundaries
- `outputs/` — All generated GeoTIFFs, GeoJSONs, PNGs, CSVs, and HTML/JSON reports
- `benchmarks/` — `GeoIntegrityBench` & `geospatial-reasoning-benchmarks` evaluation scripts
