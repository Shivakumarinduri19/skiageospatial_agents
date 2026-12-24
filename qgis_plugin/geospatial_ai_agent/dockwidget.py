import json
import os
import urllib.error
import urllib.request

from qgis.core import (
    Qgis,
    QgsCategorizedSymbolRenderer,
    QgsColorRampShader,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsFillSymbol,
    QgsGraduatedSymbolRenderer,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsPalettedRasterRenderer,
    QgsPalLayerSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRectangle,
    QgsRendererCategory,
    QgsRendererRange,
    QgsSingleBandPseudoColorRenderer,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtCore import Qt, QThread, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

# Official Dynamic World V1 classes for auto-styling LULC layers
DW_CLASSES = {
    0: ("Water", "#419BDF"),
    1: ("Trees", "#397D49"),
    2: ("Grass", "#88B053"),
    3: ("Flooded Vegetation", "#7A87C6"),
    4: ("Crops", "#E49635"),
    5: ("Shrub & Scrub", "#DFC35A"),
    6: ("Built Area", "#C4281B"),
    7: ("Bare Ground", "#A59B8F"),
    8: ("Snow & Ice", "#B39FE1"),
}

# AlphaEarth Foundations zero-label cluster palette (matches foundation_model_agent.py)
AE_CLUSTER_COLORS = [
    "#10B981", "#38BDF8", "#F59E0B", "#E11D48", "#8B5CF6",
    "#14B8A6", "#F97316", "#84CC16", "#EC4899", "#64748B",
]


def _shader_type_interpolated():
    if hasattr(QgsColorRampShader, "Type"):
        return QgsColorRampShader.Type.Interpolated
    return QgsColorRampShader.Interpolated


def _ramp_mode_continuous():
    if hasattr(QgsColorRampShader, "ClassificationMode"):
        return QgsColorRampShader.ClassificationMode.Continuous
    return QgsColorRampShader.Continuous


def _word_wrap_mode():
    if hasattr(QPlainTextEdit, "LineWrapMode"):
        return QPlainTextEdit.LineWrapMode.WidgetWidth
    return QPlainTextEdit.WidgetWidth


def _http_json(url, method="GET", payload=None, timeout=600):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # Bypass system HTTP proxy for local loopback API calls
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _AgentWorker(QThread):
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, url, payload=None, method="POST", timeout=600):
        super().__init__()
        self.url = url
        self.payload = payload
        self.method = method
        self.timeout = timeout

    def run(self):
        try:
            result = _http_json(self.url, method=self.method, payload=self.payload, timeout=self.timeout)
            self.finished_ok.emit(result)
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="ignore")
            try:
                msg = json.loads(body).get("error", body)
            except Exception:
                msg = body or str(err)
            self.failed.emit(f"HTTP {err.code}: {msg}")
        except Exception as err:
            self.failed.emit(
                f"Cannot reach local API at {self.url}.\n"
                f"Start it first with start_qgis_api.bat\n\nDetails: {err}"
            )


class GeospatialAIDockWidget(QDockWidget):
    def __init__(self, iface, parent=None):
        super().__init__("🛰️ Geospatial AI Agent", parent)
        self.iface = iface
        self.worker = None

        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setSpacing(8)

        # API URL bar
        api_row = QHBoxLayout()
        api_row.addWidget(QLabel("API:"))
        self.api_edit = QLineEdit("http://127.0.0.1:8765")
        api_row.addWidget(self.api_edit)
        self.check_btn = QPushButton("Ping")
        self.check_btn.clicked.connect(self.check_health)
        api_row.addWidget(self.check_btn)
        layout.addLayout(api_row)

        self.status_lbl = QLabel("Status: Not checked")
        self.status_lbl.setStyleSheet("color: #94a3b8; font-weight: 600;")
        layout.addWidget(self.status_lbl)

        # Quick goal chips
        layout.addWidget(QLabel("Quick Commands:"))
        q_row1 = QHBoxLayout()
        b1 = QPushButton("NDVI Adilabad")
        b1.clicked.connect(lambda: self.goal_edit.setPlainText("Compute NDVI of Adilabad and inspect visually."))
        b2 = QPushButton("LULC Adilabad")
        b2.clicked.connect(lambda: self.goal_edit.setPlainText("LULC stats of Adilabad"))
        q_row1.addWidget(b1)
        q_row1.addWidget(b2)
        layout.addLayout(q_row1)

        q_row2 = QHBoxLayout()
        b3 = QPushButton("NDVI Medak")
        b3.clicked.connect(lambda: self.goal_edit.setPlainText("Compute NDVI of Medak and inspect visually."))
        b4 = QPushButton("9 Indices Medak")
        b4.clicked.connect(lambda: self.goal_edit.setPlainText("All spectral indices for Medak"))
        q_row2.addWidget(b3)
        q_row2.addWidget(b4)
        layout.addLayout(q_row2)

        q_row3 = QHBoxLayout()
        b5 = QPushButton("AlphaEarth Change")
        b5.clicked.connect(lambda: self.goal_edit.setPlainText("AlphaEarth change detection of Adilabad"))
        b6 = QPushButton("Open Buildings")
        b6.clicked.connect(lambda: self.goal_edit.setPlainText("Open Buildings growth of Adilabad"))
        q_row3.addWidget(b5)
        q_row3.addWidget(b6)
        layout.addLayout(q_row3)

        q_row4 = QHBoxLayout()
        b7 = QPushButton("Hospitals POI")
        b7.clicked.connect(lambda: self.goal_edit.setPlainText("Find hospitals in Adilabad"))
        b8 = QPushButton("ΔNDVI 2020→2025")
        b8.clicked.connect(lambda: self.goal_edit.setPlainText("NDVI change in Adilabad 2020 to 2025"))
        q_row4.addWidget(b7)
        q_row4.addWidget(b8)
        layout.addLayout(q_row4)

        # Goal input
        layout.addWidget(QLabel("Ask the Multi-Agent System:"))
        self.goal_edit = QPlainTextEdit()
        self.goal_edit.setPlaceholderText(
            "e.g. NDVI of Adilabad\n"
            "or: LULC stats of Adilabad\n"
            "or: All spectral indices for active layer"
        )
        self.goal_edit.setMaximumHeight(90)
        self.goal_edit.setLineWrapMode(_word_wrap_mode())
        layout.addWidget(self.goal_edit)

        # Options
        self.use_active_layer_chk = QCheckBox("Use active QGIS polygon layer as AOI")
        self.auto_load_chk = QCheckBox("Auto-load styled layers into QGIS map")
        self.auto_load_chk.setChecked(True)
        self.vision_chk = QCheckBox("Run Visual Reasoning Agent (qwen3.5:4b)")
        self.vision_chk.setChecked(True)
        layout.addWidget(self.use_active_layer_chk)
        layout.addWidget(self.auto_load_chk)
        layout.addWidget(self.vision_chk)

        # Buttons
        btn_row = QHBoxLayout()
        self.plan_btn = QPushButton("Plan Only")
        self.plan_btn.clicked.connect(self.run_plan)
        self.run_btn = QPushButton("Run Agent")
        self.run_btn.setStyleSheet(
            "background-color: #10B981; color: #022c22; font-weight: bold; padding: 6px;"
        )
        self.run_btn.clicked.connect(self.run_agent)
        self.esri_btn = QPushButton("Esri Basemap")
        self.esri_btn.clicked.connect(self.add_esri_basemap)
        btn_row.addWidget(self.plan_btn)
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.esri_btn)
        layout.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)

        # Output log / Visual Reasoning report
        layout.addWidget(QLabel("Agent Trace & Visual Reasoning:"))
        self.output_view = QTextBrowser()
        self.output_view.setOpenExternalLinks(True)
        layout.addWidget(self.output_view)

        self._sync_timer = QTimer(self)
        self._sync_timer.setInterval(3000)
        self._sync_timer.timeout.connect(self._poll_qgis_commands)
        self._sync_timer.start()

        self.setWidget(root)
        self.check_health()

    def _base_url(self):
        return self.api_edit.text().strip().rstrip("/")

    def _set_busy(self, busy):
        self.run_btn.setEnabled(not busy)
        self.plan_btn.setEnabled(not busy)
        self.check_btn.setEnabled(not busy)
        if busy:
            self.progress.show()
        else:
            self.progress.hide()

    def _export_active_polygon_geojson(self):
        layer = self.iface.activeLayer()
        if layer is None or not isinstance(layer, QgsVectorLayer):
            raise ValueError("Select a Polygon Vector layer in QGIS Layers panel first.")

        # Support selected features if any, else all features
        feats = list(layer.selectedFeatures()) if layer.selectedFeatureCount() > 0 else list(layer.getFeatures())
        if not feats:
            raise ValueError(f"Active layer '{layer.name()}' has no features.")

        wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")
        xform = QgsCoordinateTransform(layer.crs(), wgs84, QgsProject.instance())

        geojson_features = []
        for f in feats:
            geom = f.geometry()
            if geom is None or geom.isEmpty():
                continue
            geom_copy = geom
            if layer.crs() != wgs84:
                geom_copy.transform(xform)
            geojson_features.append({
                "type": "Feature",
                "properties": {"id": f.id(), "layer": layer.name()},
                "geometry": json.loads(geom_copy.asJson()),
            })

        if not geojson_features:
            raise ValueError("No valid geometries found in active layer.")

        return {
            "type": "FeatureCollection",
            "features": geojson_features,
        }, layer.name()

    def check_health(self):
        self._set_busy(True)
        self.worker = _AgentWorker(f"{self._base_url()}/health", method="GET", timeout=5)
        self.worker.finished_ok.connect(self._on_health_ok)
        self.worker.failed.connect(self._on_health_fail)
        self.worker.start()

    def _on_health_ok(self, data):
        self._set_busy(False)
        gee = "GEE OK" if data.get("gee_configured") else "GEE off"
        self.status_lbl.setText(f"● Connected ({gee} · {data.get('vision_model', '')})")
        self.status_lbl.setStyleSheet("color: #10B981; font-weight: 600;")

    def _on_health_fail(self, msg):
        self._set_busy(False)
        self.status_lbl.setText("● API Offline — run start_qgis_api.bat")
        self.status_lbl.setStyleSheet("color: #f59e0b; font-weight: 600;")

    def run_plan(self):
        goal = self.goal_edit.toPlainText().strip()
        if not goal:
            QMessageBox.warning(self, "Geospatial AI Agent", "Enter a goal first.")
            return
        self._set_busy(True)
        self.output_view.setPlainText("Planning Agent is generating a workflow plan...")
        self.worker = _AgentWorker(
            f"{self._base_url()}/plan",
            payload={"goal": goal, "use_llm_rationale": True},
            method="POST",
            timeout=120,
        )
        self.worker.finished_ok.connect(self._on_plan_ok)
        self.worker.failed.connect(self._on_error)
        self.worker.start()

    def _on_plan_ok(self, plan):
        self._set_busy(False)
        lines = [
            f"<h3>🧠 Proposed Plan</h3>",
            f"<p><b>Source:</b> {plan.get('data_source')}<br>",
            f"<b>Rationale:</b> {plan.get('rationale', '')}</p><ul>",
        ]
        for s in plan.get("steps", []):
            lines.append(f"<li><b>{s['step']}. {s['agent']}</b> → <code>{s['tool']}</code>: {s['purpose']}</li>")
        lines.append("</ul>")
        self.output_view.setHtml("".join(lines))

    def run_agent(self):
        goal = self.goal_edit.toPlainText().strip()
        if not goal:
            QMessageBox.warning(self, "Geospatial AI Agent", "Enter a goal first.")
            return

        payload = {
            "goal": goal,
            "use_vision": self.vision_chk.isChecked(),
        }

        if self.use_active_layer_chk.isChecked():
            try:
                gj, layer_name = self._export_active_polygon_geojson()
                payload["aoi_geojson"] = gj
                payload["aoi_name"] = layer_name
            except Exception as err:
                QMessageBox.warning(self, "Active Layer AOI", str(err))
                return

        self._set_busy(True)
        self.output_view.setPlainText(
            "Running 8-Agent Foundation-Model Pipeline...\n"
            "• Memory → Planning → Geo/GFM → Critic → Visual Reasoning → Report\n"
            "(GEE downloads, Foundation Models & vision reasoning may take 30–120 seconds.)"
        )
        self.worker = _AgentWorker(
            f"{self._base_url()}/run",
            payload=payload,
            method="POST",
            timeout=600,
        )
        self.worker.finished_ok.connect(self._on_run_ok)
        self.worker.failed.connect(self._on_error)
        self.worker.start()

    def _on_run_ok(self, res):
        self._set_busy(False)

        loaded_names = []
        if self.auto_load_chk.isChecked():
            loaded_names = self._load_layers_into_qgis(res.get("layers", []))

        html = [
            f"<h3>✅ Run Complete ({res.get('total_duration_s', 0)}s)</h3>",
            f"<p><b>Goal:</b> {res.get('goal', '')}</p>",
        ]
        integ = res.get("integrity_report")
        if integ:
            col = "#10B981" if integ.get("decision") == "ACCEPT" else ("#F59E0B" if integ.get("decision") == "REQUEST_EVIDENCE" else "#EF4444")
            ovr = " · CRITICAL OVERRIDE" if integ.get("critical_override_triggered") else ""
            rec = integ.get("recovery_plan", {}).get("optimal_action", "—")
            html.append(
                f"<p style='color:{col};font-weight:bold;'>"
                f"🔬 GeoIntegrity S={integ.get('integrity_score', 0):.3f} · {integ.get('decision')}{ovr}"
                f"</p><p style='font-size:11px;'>Recovery: <code>{rec}</code></p>"
            )
        html.append("<h4>Execution Trace</h4><ul>")
        for t in res.get("trace", []):
            html.append(
                f"<li><b>{t['agent']}</b> · <code>{t['tool']}</code> "
                f"({t['duration_s']}s): {t['summary']}</li>"
            )
        html.append("</ul>")

        if loaded_names:
            html.append(f"<p><b>Loaded into QGIS:</b> {', '.join(loaded_names)}</p>")

        vr = res.get("visual_reasoning")
        if vr and vr.get("analysis_markdown"):
            safe_md = vr["analysis_markdown"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            safe_md = safe_md.replace("\n", "<br>")
            html.append(
                f"<h4>👁️ Visual Reasoning ({vr.get('mode')} · {vr.get('model')})</h4>"
                f"<div style='font-size:12px;'>{safe_md}</div>"
            )

        self.output_view.setHtml("".join(html))

        if loaded_names:
            self.iface.messageBar().pushMessage(
                "GeoSpatial AI Agent",
                f"Loaded {len(loaded_names)} layer(s) into QGIS!",
                level=Qgis.Info if hasattr(Qgis, "Info") else Qgis.MessageLevel.Info,
                duration=6,
            )

    def _on_error(self, msg):
        self._set_busy(False)
        self.output_view.setPlainText(f"ERROR:\n{msg}")

    def _style_raster(self, layer, style_kind):
        if style_kind == "lulc":
            classes = [
                QgsPalettedRasterRenderer.Class(cid, QColor(color), name)
                for cid, (name, color) in DW_CLASSES.items()
            ]
            renderer = QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes)
            layer.setRenderer(renderer)
            return

        if style_kind == "alphaearth_clusters":
            classes = [
                QgsPalettedRasterRenderer.Class(cid, QColor(color), f"Zone {cid + 1}")
                for cid, color in enumerate(AE_CLUSTER_COLORS)
            ]
            renderer = QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes)
            layer.setRenderer(renderer)
            return

        if style_kind in ("ndvi", "water", "builtup", "alphaearth_change", "open_buildings", "index_change", "index_change_burn"):
            shader = QgsRasterShader()
            ramp = QgsColorRampShader()
            ramp.setColorRampType(_shader_type_interpolated())
            ramp.setClassificationMode(_ramp_mode_continuous())

            if style_kind == "index_change":
                items = [
                    QgsColorRampShader.ColorRampItem(-0.4, QColor("#a50026"), "-0.40 (Severe Loss)"),
                    QgsColorRampShader.ColorRampItem(-0.1, QColor("#fdae61"), "-0.10 (Mod. Loss)"),
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#ffffbf"), "0.00 (Stable)"),
                    QgsColorRampShader.ColorRampItem(0.1, QColor("#a6d96a"), "+0.10 (Mod. Gain)"),
                    QgsColorRampShader.ColorRampItem(0.4, QColor("#006837"), "+0.40 (Strong Gain)"),
                ]
            elif style_kind == "index_change_burn":
                items = [
                    QgsColorRampShader.ColorRampItem(-0.25, QColor("#1a9850"), "-0.25 (Regrowth)"),
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#ffffbf"), "0.00 (Unburned)"),
                    QgsColorRampShader.ColorRampItem(0.27, QColor("#fdae61"), "+0.27 (Low–Mod)"),
                    QgsColorRampShader.ColorRampItem(0.44, QColor("#f46d43"), "+0.44 (Mod–High)"),
                    QgsColorRampShader.ColorRampItem(0.66, QColor("#a50026"), "+0.66+ (High)"),
                ]
            elif style_kind == "alphaearth_change":
                items = [
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#000004"), "0.00 (Stable)"),
                    QgsColorRampShader.ColorRampItem(0.05, QColor("#420a68"), "0.05 (Low)"),
                    QgsColorRampShader.ColorRampItem(0.10, QColor("#932667"), "0.10 (Moderate)"),
                    QgsColorRampShader.ColorRampItem(0.15, QColor("#dd513a"), "0.15 (Hotspot)"),
                    QgsColorRampShader.ColorRampItem(0.35, QColor("#fca50a"), "0.35 (High)"),
                    QgsColorRampShader.ColorRampItem(0.80, QColor("#fcffa4"), "0.80+ (Severe)"),
                ]
            elif style_kind == "open_buildings":
                items = [
                    QgsColorRampShader.ColorRampItem(-0.1, QColor("#4575b4"), "-0.10 (Loss)"),
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#ffffbf"), "0.00 (No Change)"),
                    QgsColorRampShader.ColorRampItem(0.1, QColor("#fdae61"), "+0.10 (Growth)"),
                    QgsColorRampShader.ColorRampItem(0.2, QColor("#d73027"), "+0.20 (High Growth)"),
                    QgsColorRampShader.ColorRampItem(0.3, QColor("#a50026"), "+0.30+ (Hotspot)"),
                ]
            elif style_kind == "ndvi":
                items = [
                    QgsColorRampShader.ColorRampItem(-0.2, QColor("#a50026"), "-0.2 (Water)"),
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#f46d43"), "0.0 (Bare)"),
                    QgsColorRampShader.ColorRampItem(0.25, QColor("#fee08b"), "0.25 (Sparse)"),
                    QgsColorRampShader.ColorRampItem(0.55, QColor("#66bd63"), "0.55 (Moderate)"),
                    QgsColorRampShader.ColorRampItem(0.85, QColor("#006837"), "0.85 (Dense)"),
                ]
            elif style_kind == "water":
                items = [
                    QgsColorRampShader.ColorRampItem(-0.6, QColor("#a50026"), "-0.6 (Dry)"),
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#f7f7f7"), "0.0"),
                    QgsColorRampShader.ColorRampItem(0.2, QColor("#74add1"), "0.2 (Wet)"),
                    QgsColorRampShader.ColorRampItem(0.6, QColor("#313695"), "0.6 (Water)"),
                ]
            else:
                items = [
                    QgsColorRampShader.ColorRampItem(-0.4, QColor("#2c7bb6"), "-0.4 (Veg)"),
                    QgsColorRampShader.ColorRampItem(0.0, QColor("#ffffbf"), "0.0"),
                    QgsColorRampShader.ColorRampItem(0.3, QColor("#d7191c"), "0.3 (Built-up)"),
                ]

            ramp.setColorRampItemList(items)
            shader.setRasterShaderFunction(ramp)
            renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
            layer.setRenderer(renderer)

    def _style_vector_aoi(self, layer, style_kind="aoi"):
        if style_kind == "route":
            symbol = QgsLineSymbol.createSimple({
                "line_color": "#10B981",
                "line_width": "1.4",
            })
        elif style_kind == "points":
            symbol = QgsMarkerSymbol.createSimple({
                "color": "#F59E0B",
                "outline_color": "#0B1120",
                "outline_width": "0.5",
                "size": "4.0",
            })
        elif style_kind == "pois":
            symbol = QgsMarkerSymbol.createSimple({
                "color": "#06B6D4",
                "outline_color": "#0B1120",
                "outline_width": "0.5",
                "size": "4.0",
            })
        elif style_kind == "decision":
            symbol = QgsFillSymbol.createSimple({
                "color": "250,204,21,85",
                "outline_color": "#FACC15",
                "outline_width": "0.9",
            })
        elif style_kind == "buildings":
            symbol = QgsFillSymbol.createSimple({
                "color": "245,158,11,150",
                "outline_color": "#B45309",
                "outline_width": "0.3",
            })
        else:
            symbol = QgsFillSymbol.createSimple({
                "color": "16,185,129,35",
                "outline_color": "#10B981",
                "outline_width": "0.8",
            })
        layer.renderer().setSymbol(symbol)

    def _load_layers_into_qgis(self, layer_specs):
        project = QgsProject.instance()
        root = project.layerTreeRoot()
        group = root.findGroup("GeoSpatial AI Outputs")
        if group is None:
            group = root.insertGroup(0, "GeoSpatial AI Outputs")

        loaded = []
        last_extent_layer = None

        for spec in layer_specs:
            path = spec.get("path", "")
            if not path or not os.path.exists(path):
                continue
            name = spec.get("name", os.path.basename(path))
            ltype = spec.get("type")
            style = spec.get("style", "raster")

            if ltype == "raster":
                lyr = QgsRasterLayer(path, name)
                if not lyr.isValid():
                    continue
                self._style_raster(lyr, style)
            elif ltype == "vector":
                lyr = QgsVectorLayer(path, name, "ogr")
                if not lyr.isValid():
                    continue
                self._style_vector_aoi(lyr, style)
            else:
                continue

            project.addMapLayer(lyr, False)
            group.addLayer(lyr)
            loaded.append(name)
            last_extent_layer = lyr

        if last_extent_layer is not None:
            self.iface.setActiveLayer(last_extent_layer)
            self.iface.mapCanvas().setExtent(last_extent_layer.extent())
            self.iface.mapCanvas().refresh()

        return loaded

    def add_esri_basemap(self):
        """Add Esri World Imagery XYZ basemap as a background layer in QGIS."""
        project = QgsProject.instance()
        for lyr in project.mapLayers().values():
            if lyr.name() == "Esri World Imagery":
                self.status_lbl.setText("Esri World Imagery already loaded.")
                return
        uri = (
            "type=xyz&url=https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}&zmax=19&zmin=0"
        )
        basemap_lyr = QgsRasterLayer(uri, "Esri World Imagery", "wms")
        if not basemap_lyr.isValid():
            QMessageBox.warning(self, "Esri Basemap", "Failed to load Esri World Imagery XYZ layer.")
            return
        project.addMapLayer(basemap_lyr, False)
        root = project.layerTreeRoot()
        root.insertLayer(len(root.children()), basemap_lyr)
        self.iface.mapCanvas().refresh()
        self.status_lbl.setText("Loaded Esri World Imagery basemap.")

    def _apply_rich_vector_style(self, layer, style_mode="auto", field=None, color=None, opacity=None, labels=False):
        """Apply Categorized, Graduated, or Simple symbology + optional opacity & labels."""
        field_names = [f.name() for f in layer.fields()]

        if style_mode == "auto":
            if "class_label" in field_names:
                style_mode = "categorized"
                field = "class_label"
            elif "priority_score" in field_names:
                style_mode = "graduated"
                field = "priority_score"
            else:
                style_mode = "simple"

        if style_mode == "categorized" and (field or "class_label") in field_names:
            fld = field or "class_label"
            palette = {
                "Vegetation": "#22C55E",
                "Water": "#0EA5E9",
                "Built-up / Structure": "#F59E0B",
                "Open / Impervious": "#A855F7",
            }
            categories = []
            for idx, val in enumerate(sorted({str(v) for v in layer.uniqueValues(layer.fields().indexFromName(fld))})):
                col = palette.get(val, AE_CLUSTER_COLORS[idx % len(AE_CLUSTER_COLORS)])
                sym = QgsFillSymbol.createSimple({"color": col, "outline_color": "#0F172A", "outline_width": "0.35"})
                categories.append(QgsRendererCategory(val, sym, val))
            if categories:
                layer.setRenderer(QgsCategorizedSymbolRenderer(fld, categories))

        elif style_mode == "graduated" and (field or "priority_score") in field_names:
            fld = field or "priority_score"
            ramp_cols = ["#1E293B", "#3B82F6", "#10B981", "#F59E0B", "#EF4444"]
            bounds = [(0.0, 0.25), (0.25, 0.45), (0.45, 0.60), (0.60, 0.75), (0.75, 1.01)]
            ranges = []
            for (lo, hi), col in zip(bounds, ramp_cols):
                sym = QgsFillSymbol.createSimple({"color": col, "outline_color": "#0F172A", "outline_width": "0.3"})
                ranges.append(QgsRendererRange(lo, hi, sym, f"{lo:.2f}–{min(1.0, hi):.2f}"))
            layer.setRenderer(QgsGraduatedSymbolRenderer(fld, ranges))

        elif color:
            sym = QgsFillSymbol.createSimple({"color": color, "outline_color": "#0F172A", "outline_width": "0.5"})
            layer.renderer().setSymbol(sym)

        if opacity is not None:
            layer.setOpacity(max(0.0, min(1.0, float(opacity))))

        if labels and field_names:
            lbl_fld = field if (field and field in field_names) else field_names[0]
            pal = QgsPalLayerSettings()
            pal.fieldName = lbl_fld
            layer.setLabeling(QgsVectorLayerSimpleLabeling(pal))
            layer.setLabelsEnabled(True)

        layer.triggerRepaint()

    def _find_layer_by_name(self, name):
        if not name:
            return self.iface.activeLayer()
        low = name.lower()
        for lyr in QgsProject.instance().mapLayers().values():
            if low in lyr.name().lower():
                return lyr
        return None

    def _push_qgis_state(self):
        try:
            canvas = self.iface.mapCanvas()
            ext = canvas.extent()
            crs = canvas.mapSettings().destinationCrs()
            wgs = QgsCoordinateReferenceSystem("EPSG:4326")
            if crs != wgs:
                ext = QgsCoordinateTransform(crs, wgs, QgsProject.instance()).transformBoundingBox(ext)
            layers_info = [
                {"name": lyr.name(), "type": "vector" if isinstance(lyr, QgsVectorLayer) else "raster"}
                for lyr in QgsProject.instance().mapLayers().values()
            ]
            _http_json(
                f"{self._base_url()}/qgis/state",
                method="POST",
                payload={
                    "layers": layers_info,
                    "crs": crs.authid(),
                    "extent_wgs84": [round(ext.xMinimum(), 5), round(ext.yMinimum(), 5), round(ext.xMaximum(), 5), round(ext.yMaximum(), 5)],
                },
                timeout=3,
            )
        except Exception:
            pass

    def _execute_qgis_command(self, cmd):
        act = cmd.get("action")
        if act == "style_layer":
            lyr = self._find_layer_by_name(cmd.get("layer_name"))
            if isinstance(lyr, QgsVectorLayer):
                self._apply_rich_vector_style(
                    lyr,
                    style_mode=cmd.get("style_mode", "auto"),
                    field=cmd.get("field"),
                    color=cmd.get("color"),
                    opacity=cmd.get("opacity"),
                    labels=bool(cmd.get("labels", False)),
                )
                self.iface.mapCanvas().refresh()
                self.status_lbl.setText(f"QGIS Control: Styled '{lyr.name()}'")

        elif act == "zoom_to":
            bbox = cmd.get("bbox_wgs84")
            if bbox and len(bbox) == 4:
                rect = QgsRectangle(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                wgs = QgsCoordinateReferenceSystem("EPSG:4326")
                dst = self.iface.mapCanvas().mapSettings().destinationCrs()
                if dst != wgs:
                    rect = QgsCoordinateTransform(wgs, dst, QgsProject.instance()).transformBoundingBox(rect)
                self.iface.mapCanvas().setExtent(rect)
                self.iface.mapCanvas().refresh()
                self.status_lbl.setText("QGIS Control: Zoomed to bbox")
            else:
                lyr = self._find_layer_by_name(cmd.get("layer_name"))
                if lyr is not None:
                    self.iface.setActiveLayer(lyr)
                    self.iface.mapCanvas().setExtent(lyr.extent())
                    self.iface.mapCanvas().refresh()
                    self.status_lbl.setText(f"QGIS Control: Zoomed to '{lyr.name()}'")

        elif act == "toggle_layer":
            lyr = self._find_layer_by_name(cmd.get("layer_name"))
            if lyr is not None:
                node = QgsProject.instance().layerTreeRoot().findLayer(lyr.id())
                if node is not None:
                    node.setItemVisibilityChecked(bool(cmd.get("visible", True)))
                    self.iface.mapCanvas().refresh()
                    self.status_lbl.setText(f"QGIS Control: Toggled '{lyr.name()}'")

        elif act == "export_map":
            out_p = cmd.get("output_path") or os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "outputs",
                "QGIS_CANVAS_EXPORT.png",
            )
            self.iface.mapCanvas().saveAsImage(out_p)
            self.status_lbl.setText(f"QGIS Control: Exported {os.path.basename(out_p)}")

        self._push_qgis_state()

    def _poll_qgis_commands(self):
        try:
            cdata = _http_json(f"{self._base_url()}/qgis/commands", method="GET", timeout=5)
            for cmd in cdata.get("commands", []):
                self._execute_qgis_command(cmd)
        except Exception:
            pass
