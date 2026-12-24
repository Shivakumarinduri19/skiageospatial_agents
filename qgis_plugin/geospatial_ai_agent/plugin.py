import os

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

from .dockwidget import GeospatialAIDockWidget


def _right_dock_area():
    if hasattr(Qt, "DockWidgetArea"):
        return Qt.DockWidgetArea.RightDockWidgetArea
    return Qt.RightDockWidgetArea


class GeospatialAIAgentPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.action = None
        self.dock = None

    def initGui(self):
        icon_path = os.path.join(self.plugin_dir, "icon.svg")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()
        self.action = QAction(icon, "Geospatial AI Agent", self.iface.mainWindow())
        self.action.setStatusTip("Open Geospatial Multi-Agent AI Dock Panel")
        self.action.setCheckable(True)
        self.action.triggered.connect(self.toggle_dock)

        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("Geospatial AI Agent", self.action)

    def toggle_dock(self, checked):
        if self.dock is None:
            self.dock = GeospatialAIDockWidget(self.iface, self.iface.mainWindow())
            self.dock.visibilityChanged.connect(self._on_visibility_changed)
            self.iface.addDockWidget(_right_dock_area(), self.dock)

        if checked:
            self.dock.show()
            self.dock.raise_()
        else:
            self.dock.hide()

    def _on_visibility_changed(self, visible):
        if self.action is not None:
            self.action.setChecked(visible)

    def unload(self):
        if self.dock is not None:
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None
        if self.action is not None:
            self.iface.removePluginMenu("Geospatial AI Agent", self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action = None
