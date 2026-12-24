"""
MCP (Model Context Protocol) Server for GeoSpatial AI Agent.

Exposes GeoAgent, Spatial Decision Intelligence, India Admin AOIs, and FastSAM-s
GPU Basemap/GeoTIFF Digitizer as native tools for Claude Desktop and Claude Code.

Run over stdio:
    D:\\GEOSPATIAL_AI_AGENT\\venv\\Scripts\\python.exe D:\\GEOSPATIAL_AI_AGENT\\agent\\mcp_server.py
"""

import base64
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent

mcp = MCPServer("geospatial-ai-agent")


def _collect_png_paths(obj, found=None):
    """Recursively collect existing .png paths from tool output dicts/lists."""
    if found is None:
        found = []
    if isinstance(obj, str):
        p = Path(obj)
        if p.suffix.lower() == ".png" and p.exists() and str(p) not in found:
            found.append(str(p))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_png_paths(v, found)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_png_paths(v, found)
    return found


def _with_map_images(result: dict, max_images: int = 4) -> list[TextContent | ImageContent]:
    """Return JSON text plus inline base64 ImageContent for any generated PNG maps."""
    items: list[TextContent | ImageContent] = [
        TextContent(type="text", text=json.dumps(result, indent=2, default=str))
    ]
    for png_path in _collect_png_paths(result)[:max_images]:
        try:
            b64 = base64.b64encode(Path(png_path).read_bytes()).decode("ascii")
            items.append(ImageContent(type="image", data=b64, mimeType="image/png"))
        except Exception:
            pass
    return items


@mcp.tool()
def geoagent_health() -> dict:
    """Check GeoSpatial AI Agent readiness (agents, tools, GEE, India shapefiles, CUDA GPU, FastSAM-s, MCP)."""
    from agent.geoagent import GeoAgent

    return GeoAgent().health()


@mcp.tool()
def list_admin_aois(state_filter: str | None = None) -> dict:
    """List available Indian states and districts from local shapefiles, optionally filtered by state."""
    from agent.geoagent import GeoAgent

    return GeoAgent().list_aois(state_filter=state_filter)


@mcp.tool()
def geoagent_history(limit: int = 15) -> list[dict]:
    """List recent multi-agent run history and metrics from SQLite memory."""
    from agent.geoagent import GeoAgent

    return GeoAgent().history(limit=limit)


@mcp.tool()
def geoagent_ask(goal: str, use_vision: bool = False) -> list[TextContent | ImageContent]:
    """Run the multi-agent geospatial pipeline for any natural-language geospatial request."""
    from agent.geoagent import GeoAgent

    res = GeoAgent().ask(goal, use_vision=use_vision)
    return _with_map_images(res)


@mcp.tool()
def geoagent_decide(
    aoi_name: str,
    domain: str = "facility_siting",
    level: str | None = None,
) -> list[TextContent | ImageContent]:
    """
    Run Spatial Decision Intelligence for an AOI and domain vertical.
    Supported domains: facility_siting, flood_priority, urban_growth_targeting, agri_drought, forest_fire_risk.
    """
    from agent.geoagent import GeoAgent

    res = GeoAgent().decide(aoi_name, domain=domain, level=level)
    return _with_map_images(res)


@mcp.tool()
def fastsam_digitize(
    aoi_name: str = "SCENE",
    raster_path: str | None = None,
    use_basemap: bool = False,
    basemap: str = "esri_imagery",
    zoom: int = 17,
    center_lat: float | None = None,
    center_lon: float | None = None,
    min_area_m2: float = 25.0,
) -> list[TextContent | ImageContent]:
    """
    Auto-digitize objects (buildings, waterbodies, parcels) on a local GeoTIFF or
    satellite basemap (esri_imagery / osm) using FastSAM-s on GPU, exporting GeoJSON/GPKG/PNG.
    """
    from agent.geoagent import GeoAgent

    res = GeoAgent().digitize(
        aoi_name=aoi_name,
        raster_path=raster_path,
        use_basemap=use_basemap,
        basemap=basemap,
        zoom=zoom,
        center_lat=center_lat,
        center_lon=center_lon,
        min_area_m2=min_area_m2,
    )
    return _with_map_images(res)


@mcp.tool()
def spatial_analysis(
    operation: str,
    layer_a: str,
    layer_b: str | None = None,
    distance_m: float = 500.0,
    dissolve_by: str | None = None,
    dissolve_all: bool = False,
    predicate: str = "intersects",
    tag: str | None = None,
) -> list[TextContent | ImageContent]:
    """
    All-in-one vector spatial analysis:
      operation: buffer, clip, intersection, union, difference, symmetric_difference,
                 dissolve, spatial_join, nearest, centroid.
      layer_a / layer_b: file path (.geojson/.gpkg/.shp/.kml) or Indian district/state name.
    """
    from agent.geoagent import GeoAgent

    res = GeoAgent().spatial(
        operation=operation,
        layer_a=layer_a,
        layer_b=layer_b,
        distance_m=distance_m,
        dissolve_by=dissolve_by,
        dissolve_all=dissolve_all,
        predicate=predicate,
        tag=tag,
    )
    return _with_map_images(res)


@mcp.tool()
def qgis_push_layer(path: str, name: str | None = None) -> dict:
    """Push a local GeoJSON, GeoPackage, or GeoTIFF layer to QGIS SkyDrive for auto-loading."""
    import urllib.request

    payload = json.dumps({"path": path, "name": name}).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8765/drive/push",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


@mcp.tool()
def qgis_control(
    action: str,
    layer_name: str | None = None,
    style_mode: str = "auto",
    field: str | None = None,
    color: str | None = None,
    opacity: float | None = None,
    labels: bool = False,
    bbox_wgs84: list[float] | None = None,
    visible: bool = True,
    output_path: str | None = None,
) -> dict:
    """
    Drive QGIS directly (like a user with a mouse):
      - action='style_layer': apply categorized, graduated, or simple symbology + opacity/labels
      - action='zoom_to': zoom/pan QGIS map canvas to layer_name or bbox_wgs84 [west,south,east,north]
      - action='toggle_layer': show/hide layer_name in QGIS Layer Tree
      - action='export_map': save live QGIS map canvas to PNG
    """
    import urllib.request

    payload = json.dumps({
        "action": action,
        "layer_name": layer_name,
        "style_mode": style_mode,
        "field": field,
        "color": color,
        "opacity": opacity,
        "labels": labels,
        "bbox_wgs84": bbox_wgs84,
        "visible": visible,
        "output_path": output_path,
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8765/qgis/command",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


@mcp.tool()
def qgis_state() -> dict:
    """Get live QGIS state (loaded layers, CRS, and current map extent)."""
    import urllib.request

    req = urllib.request.Request(
        "http://127.0.0.1:8765/qgis/state",
        headers={"Accept": "application/json"},
        method="GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    mcp.run(transport="stdio")
