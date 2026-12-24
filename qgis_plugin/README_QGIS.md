# Using Geospatial AI Agent Directly Inside QGIS

Works on **both QGIS 3.44 (PyQt5) and QGIS 4.0 (PyQt6)** with zero extra packages inside QGIS.

## Quick 3-Step Install

### 1. Start the Local Agent API Server
Double-click **`start_qgis_api.bat`** in the project root (or run in PowerShell):
```powershell
.\venv\Scripts\python.exe agent\api_server.py
```
Keep that terminal window open (`http://127.0.0.1:8765`).

### 2. Install the Plugin in QGIS
1. Open **QGIS 3.44** or **QGIS 4.0**.
2. Go to **Plugins → Manage and Install Plugins... → Install from ZIP**.
3. Select **`qgis_plugin\geospatial_ai_agent.zip`**.
4. Click **Install Plugin** and make sure **Geospatial AI Agent** is checked.

### 3. Use It!
1. Click the **Geospatial AI Agent** icon on the toolbar (or **Plugins → Geospatial AI Agent**).
2. The dock panel opens on the right and shows **`● Connected`**.
3. Try:
   - **`NDVI Adilabad`** — fetches 6-band Sentinel-2 via GEE, clips to Adilabad, runs Vision LLM, and loads the styled `RdYlGn` NDVI + boundary layer into QGIS!
   - **`LULC Adilabad`** — fetches Dynamic World V1 (10 m), computes area stats, and loads the **9-class color-coded LULC layer** right onto your map!
   - **`AlphaEarth change detection of Adilabad`** — runs zero-label 64-dim foundation model change detection and loads an `inferno`-styled hotspot layer (`0.15` threshold).
   - **`AlphaEarth clustering of Adilabad`** — runs unsupervised K-Means land-zone clustering and loads a paletted `Zone 1–10` layer.
   - **`Open Buildings growth of Adilabad`** — runs Google Open Buildings Temporal growth (`2016–2023`) and loads a `RdYlBu_r` building presence change layer.
   - **Use active QGIS polygon layer as AOI** — select any polygon layer (or selected feature) in QGIS, check the box, type `"NDVI"` or `"LULC"` or `"All spectral indices"`, and click **Run Agent**!
