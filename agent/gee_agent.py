from pathlib import Path
from datetime import date, timedelta
import json
import math
import re

import geopandas as gpd
import numpy as np
import rasterio
import requests
from shapely import force_2d


# ==========================================
# PROJECT PATHS & CONFIG
# ==========================================

AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR = AGENT_DIR.parent

OUTPUT_DIR = BASE_DIR / "outputs"
GEE_OUT_DIR = OUTPUT_DIR / "GEE"
GEE_CONFIG_FILE = AGENT_DIR / "gee_config.json"

GEE_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Direct getDownloadURL hard limit is ~50 MB; target <= 24 MB for reliable downloads
MAX_DIRECT_DOWNLOAD_BYTES = 24 * 1024 * 1024

SENSORS = {
    "Sentinel-2 SR (10m)": {
        "collection": "COPERNICUS/S2_SR_HARMONIZED",
        "native_scale": 10,
        "cloud_prop": "CLOUDY_PIXEL_PERCENTAGE",
        "bands": ["B2", "B3", "B4", "B8", "B11", "B12"],
        "band_names": ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
        "scale_factor": 0.0001,
        "red_index": 3,
        "nir_index": 4,
    },
    "Landsat 9 L2 (30m)": {
        "collection": "LANDSAT/LC09/C02/T1_L2",
        "native_scale": 30,
        "cloud_prop": "CLOUD_COVER",
        "bands": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
        "band_names": ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
        "scale_factor": 0.0000275,
        "offset": -0.2,
        "red_index": 3,
        "nir_index": 4,
    },
    "Landsat 8 L2 (30m)": {
        "collection": "LANDSAT/LC08/C02/T1_L2",
        "native_scale": 30,
        "cloud_prop": "CLOUD_COVER",
        "bands": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
        "band_names": ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],
        "scale_factor": 0.0000275,
        "offset": -0.2,
        "red_index": 3,
        "nir_index": 4,
    },
}

_EE_INITIALIZED_PROJECT = None


# ==========================================
# CONFIGURATION HELPERS
# ==========================================

def load_gee_config():
    defaults = {
        "project_id": "",
        "service_account_key": "",
        "default_sensor": "Sentinel-2 SR (10m)",
        "default_max_cloud": 20,
        "default_lookback_days": 90,
        "default_scale_mode": "auto",
    }
    if not GEE_CONFIG_FILE.exists():
        return defaults
    try:
        with open(GEE_CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        defaults.update(data)
    except Exception:
        pass
    return defaults


def save_gee_config(config):
    merged = load_gee_config()
    merged.update(config)
    with open(GEE_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=4)
    return merged


# ==========================================
# EARTH ENGINE INIT & STATUS
# ==========================================

def _import_ee():
    try:
        import ee
        return ee
    except ImportError as error:
        raise RuntimeError(
            "earthengine-api is not installed. Run: "
            ".\\venv\\Scripts\\pip.exe install earthengine-api"
        ) from error


def init_gee(project_id=None, service_account_key=None):
    """Initialize Google Earth Engine using a service account JSON key or OAuth credentials."""
    global _EE_INITIALIZED_PROJECT
    ee = _import_ee()

    cfg = load_gee_config()
    key_path_str = (
        service_account_key
        if service_account_key is not None
        else cfg.get("service_account_key", "")
    ).strip()

    proj = (project_id if project_id is not None else cfg.get("project_id", "")).strip()

    if key_path_str:
        key_path = Path(key_path_str)
        if not key_path.is_absolute():
            key_path = BASE_DIR / key_path
        if not key_path.exists():
            raise FileNotFoundError(f"Service account key file not found: {key_path}")
        with open(key_path, "r", encoding="utf-8") as f:
            sa_info = json.load(f)
        client_email = sa_info.get("client_email")
        if not client_email:
            raise ValueError(f"Missing 'client_email' in service account key: {key_path.name}")
        if not proj:
            proj = str(sa_info.get("project_id", "")).strip()

        cache_key = (proj, str(key_path))
        if _EE_INITIALIZED_PROJECT == cache_key:
            return ee

        try:
            credentials = ee.ServiceAccountCredentials(client_email, str(key_path))
            ee.Initialize(credentials=credentials, project=proj)
            _EE_INITIALIZED_PROJECT = cache_key
            return ee
        except Exception as error:
            raise RuntimeError(
                f"Could not initialize Earth Engine with service account '{client_email}' "
                f"on project '{proj}': {error}"
            ) from error

    if not proj:
        raise ValueError(
            "Google Earth Engine GCP Project ID is not configured. "
            "Enter your Project ID (and optional service account JSON key path) "
            "on the GEE Satellite Download page."
        )

    if _EE_INITIALIZED_PROJECT == (proj, ""):
        return ee

    try:
        ee.Initialize(project=proj)
        _EE_INITIALIZED_PROJECT = (proj, "")
        return ee
    except Exception as error:
        raise RuntimeError(
            f"Could not initialize Earth Engine for project '{proj}': {error}\n\n"
            "If you haven't authenticated yet, run in your terminal:\n"
            "  .\\venv\\Scripts\\earthengine.exe authenticate"
        ) from error


def check_gee_status(project_id=None, service_account_key=None):
    """Return (ok: bool, message: str)."""
    try:
        ee = init_gee(project_id=project_id, service_account_key=service_account_key)
        # Lightweight ping
        _ = ee.Number(1).getInfo()
        cfg = load_gee_config()
        proj = (project_id or cfg.get("project_id", "")).strip()
        auth_mode = "service account" if (service_account_key or cfg.get("service_account_key")) else "OAuth"
        return True, f"Connected to Google Earth Engine (project: {proj}, auth: {auth_mode})."
    except Exception as error:
        return False, str(error)


# ==========================================
# GEOMETRY & SCALE HELPERS
# ==========================================

def _gdf_to_ee_geometry(ee, gdf):
    """Convert a GeoDataFrame AOI into a simplified 2D EPSG:4326 ee.Geometry."""
    if gdf.crs is None:
        raise ValueError("AOI GeoDataFrame has no CRS defined.")

    wgs84 = gdf.to_crs("EPSG:4326").copy()
    wgs84["geometry"] = wgs84.geometry.apply(force_2d)
    union_geom = wgs84.geometry.union_all()

    # Simplify very dense India district polygons slightly so GEE request payload stays compact
    simplified = union_geom.simplify(0.001, preserve_topology=True)
    if simplified.is_empty:
        simplified = union_geom

    return ee.Geometry(simplified.__geo_interface__), wgs84


def choose_safe_scale(gdf, native_scale=10, num_bands=4, requested_scale=None):
    """
    Choose a safe pixel resolution (meters) so direct getDownloadURL stays
    well below GEE's 50 MB size limit.
    """
    if requested_scale is not None and requested_scale > 0:
        return int(requested_scale)

    try:
        utm_crs = gdf.estimate_utm_crs()
        bounds = gdf.to_crs(utm_crs).total_bounds
        width_m = max(1.0, bounds[2] - bounds[0])
        height_m = max(1.0, bounds[3] - bounds[1])
    except Exception:
        bounds = gdf.to_crs("EPSG:4326").total_bounds
        width_m = max(1.0, (bounds[2] - bounds[0]) * 111_000.0)
        height_m = max(1.0, (bounds[3] - bounds[1]) * 111_000.0)

    # float32 = 4 bytes/pixel/band
    bytes_per_pixel = num_bands * 4
    max_pixels = MAX_DIRECT_DOWNLOAD_BYTES / bytes_per_pixel
    min_scale = math.sqrt((width_m * height_m) / max_pixels)

    # Round up to a clean resolution >= native_scale
    for candidate in (10, 20, 30, 50, 60, 100, 150, 250, 500, 1000):
        if candidate >= native_scale and candidate >= min_scale:
            return candidate
    return int(math.ceil(min_scale / 100.0) * 100)


# ==========================================
# BUILD CLOUD-FREE GEE COMPOSITE
# ==========================================

def _mask_s2_clouds(ee, image):
    qa = image.select("QA60")
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    return image.updateMask(mask)


def _mask_landsat_clouds(ee, image):
    qa = image.select("QA_PIXEL")
    cloud_mask = qa.bitwiseAnd(1 << 3).eq(0)
    shadow_mask = qa.bitwiseAnd(1 << 4).eq(0)
    return image.updateMask(cloud_mask.And(shadow_mask))


def build_gee_composite(
    ee,
    ee_geom,
    sensor_name="Sentinel-2 SR (10m)",
    start_date=None,
    end_date=None,
    max_cloud=20,
):
    if sensor_name not in SENSORS:
        raise ValueError(f"Unsupported sensor '{sensor_name}'. Choose from: {list(SENSORS)}")

    cfg = SENSORS[sensor_name]

    if not end_date:
        end_date = date.today().isoformat()
    if not start_date:
        lookback = int(load_gee_config().get("default_lookback_days", 90))
        start_date = (date.today() - timedelta(days=lookback)).isoformat()

    col = (
        ee.ImageCollection(cfg["collection"])
        .filterBounds(ee_geom)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt(cfg["cloud_prop"], max_cloud))
    )

    scene_count = int(col.size().getInfo())
    if scene_count == 0:
        raise ValueError(
            f"No {sensor_name} scenes found for {start_date} to {end_date} "
            f"with cloud cover < {max_cloud}%. Try expanding the date range "
            "or raising the max cloud cover %."
        )

    if "Sentinel-2" in sensor_name:
        col = col.map(lambda img: _mask_s2_clouds(ee, img))
        composite = col.select(cfg["bands"]).median().multiply(cfg["scale_factor"])
    else:
        col = col.map(lambda img: _mask_landsat_clouds(ee, img))
        composite = (
            col.select(cfg["bands"])
            .median()
            .multiply(cfg["scale_factor"])
            .add(cfg.get("offset", 0.0))
        )

    composite = composite.rename(cfg["band_names"]).clip(ee_geom).toFloat()
    return composite, scene_count, start_date, end_date, cfg


# ==========================================
# DOWNLOAD CLIPPED GEOTIFF & RUN NDVI
# ==========================================

def download_gee_aoi(
    aoi_gdf,
    aoi_name,
    sensor_name="Sentinel-2 SR (10m)",
    start_date=None,
    end_date=None,
    max_cloud=20,
    scale=None,
    project_id=None,
    run_ndvi_after=True,
):
    """
    Download a cloud-filtered multi-band GeoTIFF composite from Google Earth Engine
    clipped to `aoi_gdf`, tag band descriptions (GREEN, RED, NIR, SWIR), and
    optionally run NDVI analysis on the downloaded AOI raster.
    """
    ee = init_gee(project_id=project_id)

    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(aoi_name).strip()).strip("_").upper() or "AOI"
    sensor_tag = "S2" if "Sentinel-2" in sensor_name else ("L9" if "9" in sensor_name else "L8")

    ee_geom, wgs84_gdf = _gdf_to_ee_geometry(ee, aoi_gdf)
    composite, scene_count, start_date, end_date, sensor_cfg = build_gee_composite(
        ee,
        ee_geom,
        sensor_name=sensor_name,
        start_date=start_date,
        end_date=end_date,
        max_cloud=max_cloud,
    )

    chosen_scale = choose_safe_scale(
        wgs84_gdf,
        native_scale=sensor_cfg["native_scale"],
        num_bands=len(sensor_cfg["band_names"]),
        requested_scale=scale,
    )

    # Export in local UTM CRS for accurate metric area & raster compatibility
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    url = composite.getDownloadURL({
        "region": ee_geom.bounds(),
        "scale": chosen_scale,
        "crs": target_crs,
        "format": "GEO_TIFF",
    })

    out_tif = GEE_OUT_DIR / f"GEE_{safe_name}_{sensor_tag}_{chosen_scale}m.tif"
    tmp_tif = GEE_OUT_DIR / f"_tmp_{safe_name}_{sensor_tag}.tif"

    resp = requests.get(url, stream=True, timeout=300)
    resp.raise_for_status()
    with open(tmp_tif, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    # Stamp clean band descriptions (GREEN, RED, NIR, SWIR) and nodata
    with rasterio.open(tmp_tif) as src:
        profile = src.profile.copy()
        profile.update(compress="deflate", nodata=-9999.0)
        data = src.read()
        data = np.where(np.isfinite(data), data, -9999.0).astype(np.float32)

    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(data)
        for idx, bname in enumerate(sensor_cfg["band_names"], start=1):
            if idx <= data.shape[0]:
                dst.set_band_description(idx, bname)

    tmp_tif.unlink(missing_ok=True)

    ndvi_report = None
    if run_ndvi_after:
        from agent import ndvi_analyzer

        ndvi_report = ndvi_analyzer.compute_ndvi_for_aoi(
            aoi_gdf,
            aoi_name=f"{aoi_name}_{sensor_tag}",
            stack_file=out_tif,
            red_band=sensor_cfg["red_index"],
            nir_band=sensor_cfg["nir_index"],
        )

    report = {
        "module": "GEE Satellite Download",
        "status": "SUCCESS",
        "aoi_name": aoi_name,
        "sensor": sensor_name,
        "collection": sensor_cfg["collection"],
        "date_range": {"start": start_date, "end": end_date},
        "max_cloud_percent": max_cloud,
        "scenes_used": scene_count,
        "scale_meters": chosen_scale,
        "crs": target_crs,
        "bands": sensor_cfg["band_names"],
        "output_geotiff": str(out_tif),
        "file_size_mb": round(out_tif.stat().st_size / (1024 * 1024), 2),
        "ndvi": ndvi_report,
    }

    report_path = GEE_OUT_DIR / "GEE_DOWNLOAD_REPORT.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report


def export_gee_to_drive(
    aoi_gdf,
    aoi_name,
    sensor_name="Sentinel-2 SR (10m)",
    start_date=None,
    end_date=None,
    max_cloud=20,
    scale=None,
    drive_folder="GEOSPATIAL_AI_AGENT",
    project_id=None,
):
    """Queue a full-resolution GeoTIFF export to Google Drive via Earth Engine."""
    ee = init_gee(project_id=project_id)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(aoi_name).strip()).strip("_").upper() or "AOI"
    sensor_tag = "S2" if "Sentinel-2" in sensor_name else ("L9" if "9" in sensor_name else "L8")

    ee_geom, wgs84_gdf = _gdf_to_ee_geometry(ee, aoi_gdf)
    composite, scene_count, start_date, end_date, sensor_cfg = build_gee_composite(
        ee,
        ee_geom,
        sensor_name=sensor_name,
        start_date=start_date,
        end_date=end_date,
        max_cloud=max_cloud,
    )

    export_scale = int(scale or sensor_cfg["native_scale"])
    try:
        target_crs = str(wgs84_gdf.estimate_utm_crs())
    except Exception:
        target_crs = "EPSG:4326"

    desc = f"GEE_{safe_name}_{sensor_tag}_{export_scale}m"
    task = ee.batch.Export.image.toDrive(
        image=composite,
        description=desc,
        folder=drive_folder,
        fileNamePrefix=desc,
        region=ee_geom,
        scale=export_scale,
        crs=target_crs,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    task.start()

    return {
        "status": "EXPORT_STARTED",
        "task_id": task.id,
        "description": desc,
        "drive_folder": drive_folder,
        "scale_meters": export_scale,
        "scenes_used": scene_count,
        "date_range": {"start": start_date, "end": end_date},
    }


def main():
    ok, msg = check_gee_status()
    print(msg)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
