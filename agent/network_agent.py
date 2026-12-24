from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import re

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pyogrio
from shapely import force_2d
from shapely.geometry import LineString, Point, mapping


# ==========================================
# PROJECT PATHS
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent

DATA_DIR = BASE_DIR / "data"
POINTS_DIR = DATA_DIR / "points"
SHAPEFILES_DIR = BASE_DIR / "shapefiles"
OUTPUT_DIR = BASE_DIR / "outputs"
NETWORK_DIR = OUTPUT_DIR / "NETWORK"
GRAPH_CACHE_DIR = NETWORK_DIR / "cache"

POINTS_DIR.mkdir(parents=True, exist_ok=True)
NETWORK_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_CACHE_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_POINT_EXTS = (".csv", ".geojson", ".json", ".gpkg", ".kml", ".shp", ".zip")

# Fallback average speeds (km/h) when OSM maxspeed tag is absent
DEFAULT_SPEEDS_KPH = {
    "motorway": 80,
    "motorway_link": 50,
    "trunk": 65,
    "trunk_link": 40,
    "primary": 55,
    "primary_link": 35,
    "secondary": 45,
    "secondary_link": 30,
    "tertiary": 35,
    "tertiary_link": 25,
    "residential": 25,
    "unclassified": 30,
    "service": 15,
    "living_street": 15,
    "track": 15,
}
MODE_FALLBACK_SPEED = {"drive": 40, "bike": 15, "walk": 5, "all": 30}


# ==========================================
# OSMNX IMPORT & HELPERS
# ==========================================

def _import_osmnx():
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    try:
        import osmnx as ox
        ox.settings.use_cache = True
        ox.settings.cache_folder = str(GRAPH_CACHE_DIR)
        ox.settings.overpass_rate_limit = False
        ox.settings.http_user_agent = "GeoSpatialAIAgent/1.0 (local geospatial research tool)"
        ox.settings.requests_timeout = 35
        return ox
    except ImportError as err:
        raise RuntimeError(
            "osmnx is not installed. Run: .\\venv\\Scripts\\pip.exe install osmnx networkx"
        ) from err


def _haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters (scalar or numpy array)."""
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _find_nearest_node(G, lon, lat):
    """Find nearest graph node using fast vectorized haversine (no scikit-learn required)."""
    node_ids = []
    node_lats = []
    node_lons = []
    for nid, data in G.nodes(data=True):
        if "y" in data and "x" in data:
            node_ids.append(nid)
            node_lats.append(float(data["y"]))
            node_lons.append(float(data["x"]))
    if not node_ids:
        raise ValueError("OSM road network graph contains no nodes.")
    dists = _haversine_m(lat, lon, np.array(node_lats), np.array(node_lons))
    best_idx = int(np.argmin(dists))
    return node_ids[best_idx], float(dists[best_idx])


def _parse_speed_kph(raw_speed, highway, network_type):
    if network_type == "walk":
        return 5.0
    if network_type == "bike":
        return 15.0

    val = raw_speed
    if isinstance(val, list):
        val = val[0] if val else None
    if val is not None and not (isinstance(val, float) and math.isnan(val)):
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(val))
        if m:
            spd = float(m.group(1))
            if "mph" in str(val).lower():
                spd *= 1.60934
            if 5 <= spd <= 140:
                return spd

    hw = highway[0] if isinstance(highway, list) and highway else highway
    return float(DEFAULT_SPEEDS_KPH.get(str(hw), MODE_FALLBACK_SPEED.get(network_type, 35)))


def _ensure_travel_times(G, network_type):
    """Populate `speed_kph` and `travel_time` (seconds) on every edge."""
    for _, _, _, data in G.edges(keys=True, data=True):
        length_m = float(data.get("length", 0.0) or 0.0)
        spd = _parse_speed_kph(data.get("maxspeed"), data.get("highway"), network_type)
        data["speed_kph"] = spd
        data["travel_time"] = length_m / (spd * 1000.0 / 3600.0) if spd > 0 else length_m


# ==========================================
# POINT DATA DISCOVERY & LOADING
# ==========================================

def list_point_files():
    if not POINTS_DIR.exists():
        return []
    return sorted([
        p for p in POINTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_POINT_EXTS
    ])


def find_hq_shapefile():
    for root in (SHAPEFILES_DIR, DATA_DIR):
        if not root.exists():
            continue
        for shp in sorted(root.rglob("*.shp")):
            if "DISTRICT_HQ" in shp.stem.upper():
                return shp
    return None


def list_district_hqs():
    shp = find_hq_shapefile()
    if shp is None:
        return []
    df = pyogrio.read_dataframe(shp, read_geometry=False)
    name_col = "HQ" if "HQ" in df.columns else ("TOWN" if "TOWN" in df.columns else df.columns[0])
    state_col = "STATE" if "STATE" in df.columns else None
    items = []
    for _, row in df.iterrows():
        n = str(row[name_col]).strip() if pd.notna(row[name_col]) else ""
        if not n:
            continue
        st = str(row[state_col]).strip() if (state_col and pd.notna(row[state_col])) else ""
        items.append((n, f"{n} ({st})" if st else n))
    # Deduplicate by name while keeping sorted order
    seen = {}
    for name, label in items:
        if name not in seen:
            seen[name] = label
    return [(k, seen[k]) for k in sorted(seen.keys())]


def load_hq_points(hq_names):
    shp = find_hq_shapefile()
    if shp is None:
        raise FileNotFoundError("DISTRICT_HQ.shp not found under shapefiles/.")
    gdf = pyogrio.read_dataframe(shp).to_crs("EPSG:4326")
    gdf["geometry"] = gdf.geometry.apply(force_2d)
    name_col = "HQ" if "HQ" in gdf.columns else "TOWN"

    rows = []
    for nm in hq_names:
        m = gdf[gdf[name_col].astype(str).str.strip().str.upper() == str(nm).strip().upper()]
        if len(m) == 0:
            raise ValueError(f"District HQ '{nm}' not found in DISTRICT_HQ.shp.")
        geom = m.iloc[0].geometry
        rows.append({
            "name": str(m.iloc[0][name_col]).strip(),
            "lon": float(geom.x),
            "lat": float(geom.y),
            "geometry": Point(geom.x, geom.y),
        })
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def load_points_from_file(file_path):
    """
    Load point locations from CSV, GeoJSON, GPKG, KML, SHP, or zipped SHP.
    Always returns an EPSG:4326 GeoDataFrame with columns: ['name', 'lat', 'lon', 'geometry'].
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Point file not found: {p}")

    ext = p.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(p)
        cols_low = {c.lower().strip(): c for c in df.columns}
        lat_col = next((cols_low[k] for k in ("lat", "latitude", "y", "northing") if k in cols_low), None)
        lon_col = next((cols_low[k] for k in ("lon", "lng", "long", "longitude", "x", "easting") if k in cols_low), None)
        if not lat_col or not lon_col:
            raise ValueError(
                f"CSV '{p.name}' must contain latitude and longitude columns "
                f"(e.g., 'lat' & 'lon'). Found: {list(df.columns)}"
            )
        name_col = next(
            (cols_low[k] for k in ("name", "label", "point", "stop", "id", "title", "hq", "town") if k in cols_low),
            None,
        )
        rows = []
        for idx, row in df.iterrows():
            if pd.isna(row[lat_col]) or pd.isna(row[lon_col]):
                continue
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            nm = str(row[name_col]).strip() if (name_col and pd.notna(row[name_col])) else f"Point {idx + 1}"
            rows.append({"name": nm, "lat": lat, "lon": lon, "geometry": Point(lon, lat)})
        gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    else:
        raw = gpd.read_file(f"zip://{p}") if ext == ".zip" else gpd.read_file(p)
        if raw.crs is None:
            raw = raw.set_crs("EPSG:4326")
        raw = raw.to_crs("EPSG:4326").copy()
        raw["geometry"] = raw.geometry.apply(force_2d)
        raw = raw[raw.geometry.notna() & (~raw.geometry.is_empty)].copy()

        name_col = next(
            (c for c in raw.columns if c.lower() in ("name", "label", "title", "id", "hq", "town", "district", "stop")),
            None,
        )
        rows = []
        for idx, (_, row) in enumerate(raw.iterrows()):
            geom = row.geometry
            pt = geom if geom.geom_type == "Point" else geom.centroid
            nm = str(row[name_col]).strip() if (name_col and pd.notna(row[name_col])) else f"Point {idx + 1}"
            rows.append({"name": nm, "lat": float(pt.y), "lon": float(pt.x), "geometry": Point(pt.x, pt.y)})
        gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")

    if len(gdf) < 2:
        raise ValueError(f"Need at least 2 point locations to compute a shortest path (found {len(gdf)}).")
    return gdf


def load_points_from_coords(coord_list):
    """Build GeoDataFrame from list of {'name', 'lat', 'lon'} dicts."""
    rows = []
    for idx, item in enumerate(coord_list):
        lat = float(item["lat"])
        lon = float(item["lon"])
        nm = str(item.get("name") or f"Point {idx + 1}").strip()
        rows.append({"name": nm, "lat": lat, "lon": lon, "geometry": Point(lon, lat)})
    if len(rows) < 2:
        raise ValueError("Provide at least 2 points (Origin and Destination).")
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


# ==========================================
# DOWNLOAD & CACHE OSM ROAD GRAPH
# ==========================================

def fetch_osm_network(points_gdf, network_type="drive", major_roads_only=False):
    ox = _import_osmnx()

    minx, miny, maxx, maxy = points_gdf.total_bounds
    span = max(maxx - minx, maxy - miny)
    pad = max(0.008, min(0.06, span * 0.18))

    west = float(minx - pad)
    south = float(miny - pad)
    east = float(maxx + pad)
    north = float(maxy + pad)

    # For wider city/inter-city spans (> ~0.08 deg ~9 km), fetch the major road network
    # so Overpass responds in seconds instead of timing out on 100k+ residential lanes.
    auto_major = major_roads_only or (span > 0.08 and network_type in ("drive", "all"))
    custom_filter = (
        '["highway"~"motorway|trunk|primary|secondary|tertiary|'
        'motorway_link|trunk_link|primary_link|secondary_link"]'
        if auto_major else None
    )

    key_str = f"{west:.4f}_{south:.4f}_{east:.4f}_{north:.4f}_{network_type}_{int(auto_major)}"
    cache_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:12]
    graphml_path = GRAPH_CACHE_DIR / f"osm_{network_type}_{cache_hash}.graphml"

    if graphml_path.exists():
        G = ox.load_graphml(graphml_path)
    else:
        kwargs = {
            "network_type": network_type,
            "simplify": True,
            "retain_all": False,
        }
        if custom_filter:
            kwargs["custom_filter"] = custom_filter

        endpoints = [
            "https://overpass.kumi.systems/api/interpreter",
            "https://lz4.overpass-api.de/api/interpreter",
            "https://overpass-api.de/api/interpreter",
        ]
        last_err = None
        G = None
        for ep in endpoints:
            ox.settings.overpass_url = ep
            try:
                # OSMnx 2.x uses bbox=(west, south, east, north) tuple
                try:
                    G = ox.graph_from_bbox(bbox=(west, south, east, north), **kwargs)
                except TypeError:
                    G = ox.graph_from_bbox(north, south, east, west, **kwargs)
                break
            except Exception as err:
                last_err = err
        if G is None:
            raise RuntimeError(f"Failed to download OSM road network from Overpass: {last_err}")

        ox.save_graphml(G, graphml_path)

    _ensure_travel_times(G, network_type)
    return G, auto_major, (west, south, east, north)


# ==========================================
# SHORTEST PATH & OUTPUT GENERATION
# ==========================================

def _edge_geom(G, u, v, data):
    if "geometry" in data and data["geometry"] is not None:
        return data["geometry"]
    return LineString([
        (float(G.nodes[u]["x"]), float(G.nodes[u]["y"])),
        (float(G.nodes[v]["x"]), float(G.nodes[v]["y"])),
    ])


def _best_edge_data(G, u, v, weight):
    edges = G.get_edge_data(u, v)
    if not edges:
        return {}
    return min(edges.values(), key=lambda d: float(d.get(weight, float("inf"))))


def _osrm_profile(network_type):
    if network_type == "walk":
        return "foot"
    if network_type == "bike":
        return "cycling"
    return "driving"


def _compute_osrm_route(points_gdf, network_type="drive", optimize="length"):
    """
    Compute exact turn-by-turn OpenStreetMap shortest path via OSRM public router
    (fast <1-2s even for 300+ km inter-district routes).
    """
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    import requests

    profile = _osrm_profile(network_type)
    coords = ";".join(f"{float(r['lon']):.6f},{float(r['lat']):.6f}" for _, r in points_gdf.iterrows())
    url = (
        f"https://router.project-osrm.org/route/v1/{profile}/{coords}"
        "?overview=full&geometries=geojson&steps=true"
    )
    resp = requests.get(
        url,
        headers={"User-Agent": "GeoSpatialAIAgent/1.0 (local geospatial research tool)"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != "Ok" or not data.get("routes"):
        raise ValueError(f"OSRM could not find a route: {data.get('message', data.get('code'))}")

    route = data["routes"][0]
    osrm_waypoints = data.get("waypoints", [])

    wp_rows = []
    for idx, (_, row) in enumerate(points_gdf.iterrows()):
        role = "origin" if idx == 0 else ("destination" if idx == len(points_gdf) - 1 else "stop")
        ow = osrm_waypoints[idx] if idx < len(osrm_waypoints) else {}
        loc = ow.get("location", [float(row["lon"]), float(row["lat"])])
        snap_m = float(ow.get("distance", 0.0) or 0.0)
        wp_rows.append({
            "order": idx + 1,
            "name": str(row["name"]),
            "role": role,
            "lat": round(float(row["lat"]), 6),
            "lon": round(float(row["lon"]), 6),
            "snapped_lat": round(float(loc[1]), 6),
            "snapped_lon": round(float(loc[0]), 6),
            "snap_distance_m": round(snap_m, 1),
            "geometry": Point(float(row["lon"]), float(row["lat"])),
        })

    route_segments = []
    leg_summaries = []
    total_len_m = float(route.get("distance", 0.0))
    total_time_s = float(route.get("duration", 0.0))

    for leg_i, leg in enumerate(route.get("legs", [])):
        from_name = wp_rows[leg_i]["name"]
        to_name = wp_rows[leg_i + 1]["name"]
        leg_steps = leg.get("steps", [])
        for step in leg_steps:
            geom_json = step.get("geometry", {})
            coords_list = geom_json.get("coordinates", [])
            if len(coords_list) < 2:
                continue
            seg_len = float(step.get("distance", 0.0) or 0.0)
            seg_dur = float(step.get("duration", 0.0) or 0.0)
            seg_spd = (seg_len / seg_dur * 3.6) if seg_dur > 0 else MODE_FALLBACK_SPEED.get(network_type, 40)
            man = step.get("maneuver", {})
            man_type = str(man.get("type", "")).replace("_", " ").title()
            man_mod = str(man.get("modifier", "")).replace("_", " ")
            maneuver_label = f"{man_type} {man_mod}".strip()
            street = step.get("name") or step.get("ref") or "Unnamed road"
            route_segments.append({
                "leg": leg_i + 1,
                "from_point": from_name,
                "to_point": to_name,
                "street_name": str(street),
                "highway": maneuver_label or "road",
                "length_m": round(seg_len, 1),
                "length_km": round(seg_len / 1000.0, 4),
                "speed_kph": round(seg_spd, 1),
                "travel_time_min": round(seg_dur / 60.0, 2),
                "geometry": LineString(coords_list),
            })

        leg_summaries.append({
            "leg": leg_i + 1,
            "from": from_name,
            "to": to_name,
            "distance_km": round(float(leg.get("distance", 0.0)) / 1000.0, 3),
            "travel_time_min": round(float(leg.get("duration", 0.0)) / 60.0, 1),
            "segments": len(leg_steps),
        })

    if not route_segments:
        full_coords = route.get("geometry", {}).get("coordinates", [])
        route_segments.append({
            "leg": 1,
            "from_point": wp_rows[0]["name"],
            "to_point": wp_rows[-1]["name"],
            "street_name": "OSM Route",
            "highway": profile,
            "length_m": round(total_len_m, 1),
            "length_km": round(total_len_m / 1000.0, 4),
            "speed_kph": round((total_len_m / total_time_s * 3.6) if total_time_s > 0 else 40, 1),
            "travel_time_min": round(total_time_s / 60.0, 2),
            "geometry": LineString(full_coords),
        })

    route_gdf = gpd.GeoDataFrame(route_segments, crs="EPSG:4326")
    wp_gdf = gpd.GeoDataFrame(wp_rows, crs="EPSG:4326")

    route_geojson = NETWORK_DIR / "SHORTEST_PATH.geojson"
    wp_geojson = NETWORK_DIR / "ROUTE_POINTS.geojson"
    route_gpkg = NETWORK_DIR / "SHORTEST_PATH.gpkg"
    segments_csv = NETWORK_DIR / "ROUTE_SEGMENTS.csv"
    map_png = NETWORK_DIR / "SHORTEST_PATH_MAP.png"
    map_html = NETWORK_DIR / "SHORTEST_PATH_ESRI_MAP.html"
    report_json = NETWORK_DIR / "NETWORK_REPORT.json"

    route_gdf.to_file(route_geojson, driver="GeoJSON")
    wp_gdf.to_file(wp_geojson, driver="GeoJSON")
    route_gdf.to_file(route_gpkg, layer="route", driver="GPKG")
    wp_gdf.to_file(route_gpkg, layer="waypoints", driver="GPKG")
    route_gdf.drop(columns=["geometry"]).to_csv(segments_csv, index=False, encoding="utf-8")

    # Render crisp dark-slate route map PNG + standalone interactive Esri HTML map
    _render_osrm_route_map(
        route_gdf, wp_gdf, map_png,
        total_km=total_len_m / 1000.0,
        total_min=total_time_s / 60.0,
        network_type=network_type,
        optimize=optimize,
    )
    _save_esri_html_map(
        route_gdf, wp_gdf, map_html,
        total_km=total_len_m / 1000.0,
        total_min=total_time_s / 60.0,
        network_type=network_type,
    )

    report = {
        "module": "OSM Road Network Analysis",
        "engine": "OSM / OSRM",
        "status": "SUCCESS",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "network_type": network_type,
        "optimize_by": optimize,
        "major_roads_only": False,
        "bbox_wgs84": [round(float(x), 5) for x in route_gdf.total_bounds.tolist()],
        "graph_nodes": int(sum(len(g.coords) for g in route_gdf.geometry)),
        "graph_edges": int(len(route_gdf)),
        "waypoint_count": len(wp_rows),
        "total_distance_km": round(total_len_m / 1000.0, 3),
        "total_travel_time_min": round(total_time_s / 60.0, 1),
        "legs": leg_summaries,
        "waypoints": wp_gdf.drop(columns=["geometry"]).to_dict(orient="records"),
        "outputs": {
            "route_geojson": str(route_geojson),
            "waypoints_geojson": str(wp_geojson),
            "route_gpkg": str(route_gpkg),
            "segments_csv": str(segments_csv),
            "map_png": str(map_png),
            "esri_html": str(map_html),
        },
    }
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report


def _save_esri_html_map(route_gdf, wp_gdf, out_html, total_km, total_min, network_type):
    """
    Generate a standalone interactive Folium HTML map with Esri basemaps
    (World Imagery, World Street Map, World Topo Map) and OpenStreetMap.
    Uses folium.GeoJson so all route segments and [lon, lat] coords render accurately.
    """
    import folium

    center_lat = float(wp_gdf["lat"].mean())
    center_lon = float(wp_gdf["lon"].mean())

    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles=None)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri — Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Esri World Street Map",
        overlay=False,
        control=True,
        show=True,
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri — Esri, Maxar, Earthstar Geographics",
        name="Esri World Imagery (Satellite)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri — Esri, USGS, NOAA",
        name="Esri World Topo Map",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attr="Labels &copy; Esri",
        name="Place & Boundary Labels",
        overlay=True,
        control=True,
        show=False,
    ).add_to(m)

    # Color-coded full route (handles all segments & multi-stop legs)
    leg_palette = ["#E11D48", "#2563EB", "#10B981", "#F59E0B", "#7C3AED"]
    for leg_id in sorted(route_gdf["leg"].unique()):
        sub = route_gdf[route_gdf["leg"] == leg_id]
        c = leg_palette[(int(leg_id) - 1) % len(leg_palette)]
        folium.GeoJson(
            sub.__geo_interface__,
            name=f"Shortest Path (Leg {int(leg_id)})",
            style_function=lambda _, col=c: {"color": col, "weight": 5, "opacity": 0.9},
            tooltip=folium.GeoJsonTooltip(
                fields=["street_name", "length_km", "travel_time_min"],
                aliases=["Road:", "Length (km):", "Est. min:"],
            ),
        ).add_to(m)

    for _, row in wp_gdf.iterrows():
        role = row["role"]
        col = "green" if role == "origin" else ("red" if role == "destination" else "blue")
        folium.Marker(
            [float(row["lat"]), float(row["lon"])],
            popup=f"{row['order']}. {row['name']} ({role}) · snap {row['snap_distance_m']} m",
            tooltip=f"{row['order']}. {row['name']}",
            icon=folium.Icon(color=col),
        ).add_to(m)

    # Title badge
    title_html = (
        f'<div style="position:fixed;top:12px;left:56px;z-index:9999;'
        f'background:rgba(15,23,42,0.88);color:#f8fafc;padding:8px 14px;'
        f'border-radius:8px;font-family:sans-serif;font-size:13px;'
        f'border:1px solid #10B981;">'
        f'<b>Shortest Path ({network_type.title()})</b> · '
        f'{total_km:.2f} km · est. {total_min:.1f} min</div>'
    )
    m.get_root().html.add_child(folium.Element(title_html))

    folium.LayerControl(collapsed=False).add_to(m)

    b = route_gdf.total_bounds
    m.fit_bounds([[float(b[1]), float(b[0])], [float(b[3]), float(b[2])]])
    m.save(str(out_html))
    return out_html


def _render_osrm_route_map(route_gdf, wp_gdf, out_png, total_km, total_min, network_type, optimize):
    fig, ax = plt.subplots(figsize=(11, 9), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")

    leg_colors = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#FB7185"]
    for leg_id in sorted(route_gdf["leg"].unique()):
        sub = route_gdf[route_gdf["leg"] == leg_id]
        c = leg_colors[(int(leg_id) - 1) % len(leg_colors)]
        sub.plot(ax=ax, color=c, linewidth=3.8, zorder=3, label=f"Leg {leg_id}")

    for _, row in wp_gdf.iterrows():
        role = row["role"]
        color = "#22C55E" if role == "origin" else ("#EF4444" if role == "destination" else "#38BDF8")
        ax.scatter(row["lon"], row["lat"], s=150, color=color, edgecolor="#F8FAFC", linewidth=1.7, zorder=5)
        ax.text(
            row["lon"], row["lat"],
            f"  {row['order']}. {row['name']}",
            color="#F8FAFC",
            fontsize=9.5,
            fontweight="bold",
            va="center",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor=color, alpha=0.9),
        )

    minx, miny, maxx, maxy = route_gdf.total_bounds
    dx = max(0.01, (maxx - minx) * 0.14)
    dy = max(0.01, (maxy - miny) * 0.14)
    ax.set_xlim(minx - dx, maxx + dx)
    ax.set_ylim(miny - dy, maxy + dy)

    ax.set_title(
        f"OpenStreetMap Shortest Path ({network_type.title()} · OSM/OSRM)\n"
        f"Total Distance: {total_km:.2f} km  |  Est. Travel Time: {total_min:.1f} min  |  "
        f"Waypoints: {len(wp_gdf)}",
        color="#F8FAFC",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.grid(True, linestyle=":", color="#1E293B", alpha=0.8)
    ax.legend(loc="best", facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)


def compute_shortest_path(
    points_gdf,
    network_type="drive",
    optimize="length",
    major_roads_only=False,
    engine="auto",
):
    """
    Compute shortest path across ordered points using OpenStreetMap road networks.

    engine:
      - 'auto': Fast OSM/OSRM turn-by-turn router first (<1-2s), falls back to OSMnx+NetworkX graph.
      - 'osrm': OSM/OSRM only.
      - 'osmnx': Local OSMnx+NetworkX graph via Overpass API.
    """
    if len(points_gdf) < 2:
        raise ValueError("Need at least 2 points to find a shortest path.")

    if engine in ("auto", "osrm"):
        try:
            print(f"\nComputing OSM '{network_type}' route via OSRM...")
            rep = _compute_osrm_route(points_gdf, network_type=network_type, optimize=optimize)
            print(f"OSRM route complete: {rep['total_distance_km']:.2f} km, est. {rep['total_travel_time_min']:.1f} min")
            return rep
        except Exception as osrm_err:
            if engine == "osrm":
                raise
            print(f"OSRM unavailable ({osrm_err}); falling back to OSMnx/Overpass...")

    weight_key = "travel_time" if optimize == "travel_time" else "length"

    print(f"\nFetching OSM '{network_type}' road network...")
    G, used_major, bbox_used = fetch_osm_network(
        points_gdf, network_type=network_type, major_roads_only=major_roads_only
    )
    print(f"Network loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges (major_only={used_major})")

    # Work on largest strongly connected component if routing directed drive/bike
    try:
        largest_cc = max(nx.strongly_connected_components(G), key=len)
        if len(largest_cc) > 0:
            G_route = G.subgraph(largest_cc).copy()
        else:
            G_route = G
    except Exception:
        G_route = G

    # Snap each waypoint to nearest road node
    snapped_nodes = []
    wp_rows = []
    for idx, (_, row) in enumerate(points_gdf.iterrows()):
        nid, snap_m = _find_nearest_node(G_route, float(row["lon"]), float(row["lat"]))
        role = "origin" if idx == 0 else ("destination" if idx == len(points_gdf) - 1 else "stop")
        snapped_nodes.append(nid)
        wp_rows.append({
            "order": idx + 1,
            "name": str(row["name"]),
            "role": role,
            "lat": round(float(row["lat"]), 6),
            "lon": round(float(row["lon"]), 6),
            "snapped_lat": round(float(G_route.nodes[nid]["y"]), 6),
            "snapped_lon": round(float(G_route.nodes[nid]["x"]), 6),
            "snap_distance_m": round(snap_m, 1),
            "geometry": Point(float(row["lon"]), float(row["lat"])),
        })

    route_segments = []
    leg_summaries = []
    total_len_m = 0.0
    total_time_s = 0.0

    for leg_i in range(len(snapped_nodes) - 1):
        u_start = snapped_nodes[leg_i]
        u_end = snapped_nodes[leg_i + 1]
        from_name = wp_rows[leg_i]["name"]
        to_name = wp_rows[leg_i + 1]["name"]

        try:
            node_path = nx.shortest_path(G_route, u_start, u_end, weight=weight_key)
        except nx.NetworkXNoPath as err:
            raise ValueError(
                f"No drivable/connected OSM path found between '{from_name}' and '{to_name}'. "
                "Try expanding area or switching network_type to 'all'."
            ) from err

        leg_len_m = 0.0
        leg_time_s = 0.0
        for a, b in zip(node_path[:-1], node_path[1:]):
            edata = _best_edge_data(G_route, a, b, weight_key)
            seg_len = float(edata.get("length", 0.0) or 0.0)
            seg_time = float(edata.get("travel_time", 0.0) or 0.0)
            seg_spd = float(edata.get("speed_kph", MODE_FALLBACK_SPEED.get(network_type, 35)))
            raw_name = edata.get("name")
            if isinstance(raw_name, list):
                seg_name = " / ".join(str(x) for x in raw_name)
            else:
                seg_name = str(raw_name) if raw_name and not (isinstance(raw_name, float) and math.isnan(raw_name)) else "Unnamed road"
            raw_hw = edata.get("highway")
            seg_hw = "/".join(str(x) for x in raw_hw) if isinstance(raw_hw, list) else str(raw_hw or "road")

            geom = _edge_geom(G_route, a, b, edata)
            route_segments.append({
                "leg": leg_i + 1,
                "from_point": from_name,
                "to_point": to_name,
                "street_name": seg_name,
                "highway": seg_hw,
                "length_m": round(seg_len, 1),
                "length_km": round(seg_len / 1000.0, 4),
                "speed_kph": round(seg_spd, 1),
                "travel_time_min": round(seg_time / 60.0, 2),
                "geometry": geom,
            })
            leg_len_m += seg_len
            leg_time_s += seg_time

        leg_summaries.append({
            "leg": leg_i + 1,
            "from": from_name,
            "to": to_name,
            "distance_km": round(leg_len_m / 1000.0, 3),
            "travel_time_min": round(leg_time_s / 60.0, 1),
            "segments": len(node_path) - 1,
        })
        total_len_m += leg_len_m
        total_time_s += leg_time_s

    route_gdf = gpd.GeoDataFrame(route_segments, crs="EPSG:4326")
    wp_gdf = gpd.GeoDataFrame(wp_rows, crs="EPSG:4326")

    # Save GeoJSON & GeoPackage
    route_geojson = NETWORK_DIR / "SHORTEST_PATH.geojson"
    wp_geojson = NETWORK_DIR / "ROUTE_POINTS.geojson"
    route_gpkg = NETWORK_DIR / "SHORTEST_PATH.gpkg"
    segments_csv = NETWORK_DIR / "ROUTE_SEGMENTS.csv"
    map_png = NETWORK_DIR / "SHORTEST_PATH_MAP.png"
    report_json = NETWORK_DIR / "NETWORK_REPORT.json"

    route_gdf.to_file(route_geojson, driver="GeoJSON")
    wp_gdf.to_file(wp_geojson, driver="GeoJSON")
    route_gdf.to_file(route_gpkg, layer="route", driver="GPKG")
    wp_gdf.to_file(route_gpkg, layer="waypoints", driver="GPKG")

    seg_df = route_gdf.drop(columns=["geometry"])
    seg_df.to_csv(segments_csv, index=False, encoding="utf-8")

    # Render static map PNG + standalone interactive Esri HTML map
    map_html = NETWORK_DIR / "SHORTEST_PATH_ESRI_MAP.html"
    _render_route_map(
        G_route, route_gdf, wp_gdf, map_png,
        total_km=total_len_m / 1000.0,
        total_min=total_time_s / 60.0,
        network_type=network_type,
        optimize=optimize,
        used_major=used_major,
    )
    _save_esri_html_map(
        route_gdf, wp_gdf, map_html,
        total_km=total_len_m / 1000.0,
        total_min=total_time_s / 60.0,
        network_type=network_type,
    )

    report = {
        "module": "OSM Road Network Analysis",
        "status": "SUCCESS",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "network_type": network_type,
        "optimize_by": optimize,
        "major_roads_only": used_major,
        "bbox_wgs84": [round(x, 5) for x in bbox_used],
        "graph_nodes": int(G_route.number_of_nodes()),
        "graph_edges": int(G_route.number_of_edges()),
        "waypoint_count": len(wp_rows),
        "total_distance_km": round(total_len_m / 1000.0, 3),
        "total_travel_time_min": round(total_time_s / 60.0, 1),
        "legs": leg_summaries,
        "waypoints": wp_gdf.drop(columns=["geometry"]).to_dict(orient="records"),
        "outputs": {
            "route_geojson": str(route_geojson),
            "waypoints_geojson": str(wp_geojson),
            "route_gpkg": str(route_gpkg),
            "segments_csv": str(segments_csv),
            "map_png": str(map_png),
            "esri_html": str(map_html),
        },
    }
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"Shortest path complete: {report['total_distance_km']:.2f} km, est. {report['total_travel_time_min']:.1f} min")
    return report


def _render_route_map(G, route_gdf, wp_gdf, out_png, total_km, total_min, network_type, optimize, used_major):
    fig, ax = plt.subplots(figsize=(11, 9), facecolor="#0B1120")
    ax.set_facecolor("#0B1120")

    # Background OSM edges (cap draw count for speed on dense city graphs)
    max_bg_edges = 25000
    bg_xs, bg_ys = [], []
    for idx, (u, v, data) in enumerate(G.edges(data=True)):
        if idx >= max_bg_edges:
            break
        geom = _edge_geom(G, u, v, data)
        xs, ys = geom.xy
        ax.plot(xs, ys, color="#334155", linewidth=0.55, alpha=0.65, zorder=1)

    # Highlighted shortest path
    route_gdf.plot(ax=ax, color="#10B981", linewidth=3.4, zorder=3, label="Shortest Path")

    # Markers
    for _, row in wp_gdf.iterrows():
        role = row["role"]
        color = "#22C55E" if role == "origin" else ("#EF4444" if role == "destination" else "#38BDF8")
        ax.scatter(row["lon"], row["lat"], s=140, color=color, edgecolor="#F8FAFC", linewidth=1.6, zorder=5)
        ax.text(
            row["lon"], row["lat"],
            f"  {row['order']}. {row['name']}",
            color="#F8FAFC",
            fontsize=9,
            fontweight="bold",
            va="center",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", edgecolor=color, alpha=0.85),
        )

    opt_lbl = "Fastest Time" if optimize == "travel_time" else "Shortest Distance"
    road_lbl = "Major Roads" if used_major else "Full Road Network"
    ax.set_title(
        f"OSM Shortest Path ({network_type.title()} · {opt_lbl} · {road_lbl})\n"
        f"Total Distance: {total_km:.2f} km  |  Est. Travel Time: {total_min:.1f} min  |  "
        f"Waypoints: {len(wp_gdf)}",
        color="#F8FAFC",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.grid(True, linestyle=":", color="#1E293B", alpha=0.8)

    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)


def main():
    files = list_point_files()
    if files:
        pts = load_points_from_file(files[0])
    else:
        pts = load_hq_points(["MEDAK", "HYDERABAD"])
    compute_shortest_path(pts, network_type="drive", optimize="length")


if __name__ == "__main__":
    main()
