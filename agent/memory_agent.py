from pathlib import Path
from datetime import datetime
import json
import sqlite3


# ==========================================
# MEMORY AGENT (PERSISTENT SQLITE STORE)
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = OUTPUT_DIR / "agent_memory.db"


def _connect():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            goal TEXT NOT NULL,
            aoi_name TEXT,
            data_source TEXT,
            status TEXT,
            critic_verdict TEXT,
            duration_s REAL,
            metrics_json TEXT,
            report_path TEXT
        )
        """
    )
    conn.commit()
    return conn


def _extract_key_metrics(stats):
    m = {}
    if stats.get("ndvi"):
        m["ndvi_mean"] = stats["ndvi"].get("mean")
        m["vegetated_pct"] = stats["ndvi"].get("vegetated_percentage")
    if stats.get("lulc"):
        m["lulc_dominant"] = stats["lulc"].get("dominant_class")
        m["lulc_total_km2"] = stats["lulc"].get("total_area_km2")
        for c in stats["lulc"].get("classes", []):
            if c["class_name"] == "Trees":
                m["trees_pct"] = c["percentage"]
            elif c["class_name"] == "Crops":
                m["crops_pct"] = c["percentage"]
            elif c["class_name"] == "Built Area":
                m["built_pct"] = c["percentage"]
    if stats.get("terrain_dem"):
        m["elev_mean_m"] = stats["terrain_dem"].get("elevation_mean_m")
    if stats.get("rainfall"):
        m["rainfall_mean_mm"] = stats["rainfall"].get("rainfall_total_mean_mm")
    if stats.get("temperature"):
        m["temp_mean_c"] = stats["temperature"].get("temp_mean_c")
    if stats.get("network_analysis"):
        m["route_km"] = stats["network_analysis"].get("total_distance_km")
    if stats.get("alphaearth_change"):
        st_c = stats["alphaearth_change"].get("statistics", {})
        m["ae_change_mean"] = st_c.get("mean")
        m["ae_hotspot_km2"] = st_c.get("hotspot_area_km2")
        m["ae_hotspot_pct"] = st_c.get("hotspot_percentage")
    if stats.get("alphaearth_clustering"):
        m["ae_clusters"] = stats["alphaearth_clustering"].get("n_clusters")
        m["ae_total_km2"] = stats["alphaearth_clustering"].get("total_area_km2")
    if stats.get("open_buildings"):
        ob = stats["open_buildings"]
        s2 = ob.get("stats_end", {})
        m["ob_footprint_km2"] = s2.get("built_footprint_km2")
        m["ob_max_height_m"] = s2.get("max_height_m")
        m["ob_est_buildings"] = s2.get("estimated_buildings")
        m["ob_growth_pct"] = ob.get("building_growth_pct")
    if stats.get("pois"):
        m["poi_count"] = stats["pois"].get("poi_count")
        m["poi_density_km2"] = stats["pois"].get("density_per_km2")
    if stats.get("sar_flood"):
        m["sar_flood_km2"] = stats["sar_flood"].get("statistics", {}).get("water_or_flood_km2")
    if stats.get("fastsam_digitize"):
        m["fastsam_polygons"] = stats["fastsam_digitize"].get("polygon_count")
        m["fastsam_area_km2"] = stats["fastsam_digitize"].get("total_area_km2")
    if stats.get("index_change"):
        m["index_change_mean"] = stats["index_change"].get("statistics", {}).get("mean")
        m["index_change_area_km2"] = stats["index_change"].get("statistics", {}).get("total_area_km2")
    return m


def recall_previous(aoi_name):
    """Fetch the most recent previous run for the given AOI name."""
    if not aoi_name:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM runs WHERE UPPER(aoi_name) = UPPER(?) ORDER BY id DESC LIMIT 1",
            (str(aoi_name),),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "timestamp": row["timestamp"],
        "goal": row["goal"],
        "aoi_name": row["aoi_name"],
        "data_source": row["data_source"],
        "critic_verdict": row["critic_verdict"],
        "metrics": json.loads(row["metrics_json"] or "{}"),
    }


def compute_deltas(previous_run, current_stats):
    """Compare numeric metrics between a recalled previous run and the current run."""
    if not previous_run:
        return []
    prev_m = previous_run.get("metrics", {})
    curr_m = _extract_key_metrics(current_stats)
    deltas = []
    for k, curr_val in curr_m.items():
        if isinstance(curr_val, (int, float)) and isinstance(prev_m.get(k), (int, float)):
            diff = round(curr_val - prev_m[k], 4)
            deltas.append({
                "metric": k,
                "previous": prev_m[k],
                "current": curr_val,
                "delta": diff,
            })
    return deltas


def save_run(goal, aoi_name, data_source, status, critic_verdict, duration_s, stats, report_path):
    metrics = _extract_key_metrics(stats)
    ts = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (timestamp, goal, aoi_name, data_source, status, critic_verdict, duration_s, metrics_json, report_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(goal),
                str(aoi_name) if aoi_name else None,
                str(data_source),
                str(status),
                str(critic_verdict),
                float(duration_s),
                json.dumps(metrics),
                str(report_path),
            ),
        )
        conn.commit()
        return cur.lastrowid


def list_recent_runs(limit=15):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, goal, aoi_name, data_source, status, critic_verdict, duration_s, metrics_json "
            "FROM runs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [
        {
            "run_id": r["id"],
            "timestamp": r["timestamp"],
            "aoi": r["aoi_name"] or "—",
            "source": r["data_source"],
            "status": r["status"],
            "critic": r["critic_verdict"],
            "duration_s": r["duration_s"],
            "goal": r["goal"][:80],
        }
        for r in rows
    ]
