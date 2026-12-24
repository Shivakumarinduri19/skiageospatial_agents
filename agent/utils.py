"""
Shared lightweight utilities used uniformly across the GeoSpatial AI Agent codebase.
"""

from pathlib import Path
import json
import re


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def safe_name(name, default="AOI"):
    """Normalize an AOI or file label into an uppercase filesystem-safe token."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip()).strip("_").upper()
    return cleaned or default


def inject_ssl():
    """Enable OS certificate trust store for corporate SSL-inspecting proxies."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass


def safe_write_json(target_path, payload, indent=None):
    """Write JSON/GeoJSON safely; fall back to *_latest.* if locked by QGIS on Windows."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=indent, default=str)
    try:
        target.write_text(text, encoding="utf-8")
        return str(target)
    except (PermissionError, OSError):
        alt = target.with_name(f"{target.stem}_latest{target.suffix}")
        alt.write_text(text, encoding="utf-8")
        return str(alt)


def safe_write_vector(gdf, target_path, driver="GeoJSON"):
    """Write vector file safely; reuse or write *_latest.* if locked by QGIS on Windows."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        gdf.to_file(target, driver=driver)
        return str(target)
    except (PermissionError, OSError):
        if target.exists() and target.stat().st_size > 0:
            return str(target)
        alt = target.with_name(f"{target.stem}_latest{target.suffix}")
        gdf.to_file(alt, driver=driver)
        return str(alt)


def resolve_aoi(aoi_name=None, level=None, aoi_gdf=None):
    """
    Resolve an AOI GeoDataFrame uniformly from:
      1. Provided `aoi_gdf`
      2. India shapefiles or Global AOI (`vector_agent.load_admin_polygon`)
      3. First uploaded vector in `data/vectors/`
    Returns `(aoi_gdf, resolved_name)`.
    """
    from agent import vector_agent

    if aoi_gdf is not None:
        return aoi_gdf, (aoi_name or "CUSTOM_AOI")

    if aoi_name:
        gdf, match = vector_agent.load_admin_polygon(aoi_name, level=level)
        return gdf, match["name"]

    vectors = vector_agent.list_vector_files()
    if vectors:
        return vector_agent.read_vector_file(vectors[0]), vectors[0].stem

    raise ValueError("No AOI found. Specify a district/state/city name or upload a vector.")
