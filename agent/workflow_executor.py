
from pathlib import Path
import json
import os
import subprocess
import sys
from datetime import datetime
from urllib.parse import urlparse

import ollama


def get_ollama_client():
    host = os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    parsed = urlparse(host if "://" in host else f"http://{host}")
    is_local = (parsed.hostname or "").lower() in ("127.0.0.1", "localhost", "::1")
    return ollama.Client(host=host, trust_env=not is_local)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
AGENT_DIR = BASE_DIR / "agent"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "qwen3:4b"


# ==========================================
# APPROVED OPERATIONS
# ==========================================

OPERATIONS = {
    "inspection": {
        "script": "data_inspector.py",
        "outputs": [
            "LISS3_INSPECTION.csv",
            "LISS3_INSPECTION.json"
        ]
    },

    "quality_assessment": {
        "script": "quality_assessor.py",
        "outputs": [
            "LISS3_QUALITY_REPORT.csv",
            "LISS3_QUALITY_REPORT.json"
        ]
    },

    "band_identification": {
        "script": "band_identifier.py",
        "outputs": [
            "LISS3_BAND_INVENTORY.csv",
            "LISS3_BAND_INVENTORY.json"
        ]
    },

    "preprocessing": {
        "script": "preprocessor.py",
        "outputs": [
            "PREPROCESSED/LISS3_MULTIBAND_STACK.tif",
            "PREPROCESSED/LISS3_FALSE_COLOUR.tif",
            "PREPROCESSED/LISS3_FALSE_COLOUR.png",
            "PREPROCESSED/PREPROCESSING_REPORT.json"
        ]
    },

    "ndvi_analysis": {
        "script": "ndvi_analyzer.py",
        "outputs": [
            "NDVI/LISS3_NDVI.tif",
            "NDVI/LISS3_NDVI.png",
            "NDVI/NDVI_REPORT.json",
            "NDVI/NDVI_SUMMARY.csv"
        ]
    },

    "vector_analysis": {
        "script": "vector_agent.py",
        "outputs": [
            "VECTOR/VECTOR_ANALYSIS_REPORT.json",
            "VECTOR/VECTOR_FEATURES_SUMMARY.csv",
            "VECTOR/VECTOR_AOI_MAP.png"
        ]
    },

    "gee_download": {
        "script": "gee_agent.py",
        "outputs": [
            "GEE/GEE_DOWNLOAD_REPORT.json"
        ]
    },

    "lulc_analysis": {
        "script": "lulc_agent.py",
        "outputs": [
            "LULC/LULC_LATEST_REPORT.json"
        ]
    },

    "network_analysis": {
        "script": "network_agent.py",
        "outputs": [
            "NETWORK/NETWORK_REPORT.json",
            "NETWORK/SHORTEST_PATH.geojson",
            "NETWORK/SHORTEST_PATH_MAP.png"
        ]
    }
}

DEPENDENCIES = {
    "inspection": [],
    "quality_assessment": [],
    "band_identification": [],
    "preprocessing": [
        "band_identification",
        "quality_assessment"
    ],
    "ndvi_analysis": [
        "band_identification"
    ],
    "vector_analysis": [],
    "gee_download": [],
    "lulc_analysis": [],
    "network_analysis": []
}


# ==========================================
# ASK OLLAMA FOR A PLAN
# ==========================================

def generate_plan(user_task):

    prompt = f"""
You are a geospatial workflow planner.

User task:
{user_task}

Available operations:

1. inspection
2. quality_assessment
3. band_identification
4. preprocessing
5. ndvi_analysis
6. vector_analysis
7. gee_download

Rules:

- Select only operations needed for the task.
- Do not invent operations.
- Return operations in execution order.
- Preprocessing requires band_identification
  and quality_assessment.
- ndvi_analysis computes NDVI ((NIR - RED) / (NIR + RED)),
  land-cover vegetation classes, area summary, and quicklook PNG.
  Use ndvi_analysis when the user asks for NDVI, vegetation index,
  greenness, crop health, or vegetation cover analysis.
- ndvi_analysis requires band_identification.
- vector_analysis inspects uploaded vector data (shapefile/GeoJSON/GPKG/KML),
  checks projection/CRS against satellite data, calculates area (km2/ha),
  checks overlap, clips vector/raster to AOI, and exports clipped AOI files.
- gee_download verifies Google Earth Engine API connectivity / downloads satellite
  imagery (Sentinel-2, Landsat) for any AOI outside local data.
- Never include shell commands or Python code.
- Do not assume band filenames or band identities.
- If essential information is missing, explain it.
- Do not claim that an operation has been executed.

Return ONLY valid JSON in this format:

{{
  "task": "short task description",
  "operations": [
    "inspection",
    "quality_assessment"
  ],
  "reason": "Why these operations are required",
  "missing_information": []
}}
"""

    response = get_ollama_client().chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You generate safe geospatial workflow plans. "
                    "Return JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        format="json",
        options={"temperature": 0}
    )

    return json.loads(
        response["message"]["content"]
    )


# ==========================================
# VALIDATE AI PLAN
# ==========================================

def validate_plan(plan):

    if not isinstance(plan, dict):
        raise ValueError("Invalid plan format.")

    operations = plan.get("operations")

    if not isinstance(operations, list) or not operations:
        raise ValueError("No valid operations supplied.")

    for operation in operations:

        if operation not in OPERATIONS:
            raise ValueError(
                f"Unapproved operation: {operation}"
            )

    if len(operations) != len(set(operations)):
        raise ValueError("Duplicate operations detected.")

    for operation in operations:

        required = DEPENDENCIES[operation]

        for dependency in required:

            if dependency not in operations:
                raise ValueError(
                    f"{operation} requires {dependency}."
                )

            if operations.index(dependency) > operations.index(operation):
                raise ValueError(
                    f"{dependency} must run before {operation}."
                )

    return True


# ==========================================
# CHECK REQUIRED INPUTS
# ==========================================

def check_inputs(operations):

    data_dir = BASE_DIR / "data"

    if not data_dir.exists():
        raise FileNotFoundError(
            "Data folder does not exist."
        )

    raster_files = (
        list(data_dir.glob("*.tif"))
        + list(data_dir.glob("*.tiff"))
    )

    if not raster_files:
        raise FileNotFoundError(
            "No GeoTIFF files found."
        )

    if "preprocessing" in operations:

        config = AGENT_DIR / "band_config.json"

        if not config.exists():
            raise FileNotFoundError(
                "band_config.json is missing."
            )

    if "vector_analysis" in operations:

        vector_dir = data_dir / "vectors"
        shapefiles_dir = BASE_DIR / "shapefiles"
        supported = (".shp", ".geojson", ".json", ".gpkg", ".kml", ".zip")
        vector_files = (
            [p for p in vector_dir.iterdir() if p.is_file() and p.suffix.lower() in supported]
            if vector_dir.exists() else []
        )
        admin_shps = (
            list(shapefiles_dir.rglob("*.shp"))
            if shapefiles_dir.exists() else []
        )
        if not vector_files and not admin_shps:
            raise FileNotFoundError(
                "No vector files found in data/vectors/ or shapefiles/. "
                "Upload a Shapefile (.zip/.shp), GeoJSON, GeoPackage, or KML first."
            )


# ==========================================
# EXECUTE APPROVED OPERATIONS
# ==========================================

def execute_operation(operation):

    details = OPERATIONS[operation]

    script_path = AGENT_DIR / details["script"]

    if not script_path.exists():
        raise FileNotFoundError(
            f"Script missing: {script_path}"
        )

    print("\n--------------------------------")
    print("EXECUTING:", operation)
    print("--------------------------------")

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        timeout=3600
    )

    print(result.stdout)

    if result.stderr:
        print("ERROR / WARNINGS:")
        print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"{operation} failed with exit code "
            f"{result.returncode}"
        )

    missing_outputs = []

    for output in details["outputs"]:

        output_path = OUTPUT_DIR / output

        if not output_path.is_file():
            missing_outputs.append(str(output_path))

    if missing_outputs:
        raise RuntimeError(
            "Expected outputs missing: "
            + ", ".join(missing_outputs)
        )

    return "SUCCESS"


# ==========================================
# SAVE EXECUTION REPORT
# ==========================================

def save_execution_report(
    task,
    plan,
    results,
    status
):

    report = {
        "project": "Geospatial AI Agent",
        "satellite": "Resourcesat-2 LISS-3",
        "task": task,
        "execution_time": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "plan": plan,
        "execution_results": results,
        "final_status": status
    }

    report_path = (
        OUTPUT_DIR / "EXECUTION_REPORT.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nExecution report saved:")
    print(report_path)


# ==========================================
# MAIN AGENT
# ==========================================

def main():

    print("\n====================================")
    print(" AUTONOMOUS GEOSPATIAL AI AGENT")
    print("====================================")

    print("\nAvailable operations:")

    for operation in OPERATIONS:
        print("-", operation)

    user_task = input(
        "\nDescribe your geospatial task: "
    ).strip()

    if not user_task:
        print("No task provided.")
        return

    try:

        print("\nAsking Ollama to plan workflow...")

        plan = generate_plan(user_task)

        validate_plan(plan)

        check_inputs(plan["operations"])

        print("\n====================================")
        print(" AI GENERATED WORKFLOW")
        print("====================================")

        print(json.dumps(plan, indent=4))

        approval = input(
            "\nApprove this workflow? (yes/no): "
        ).strip().lower()

        if approval != "yes":

            print("\nExecution cancelled by user.")

            save_execution_report(
                user_task,
                plan,
                [],
                "CANCELLED"
            )

            return

        results = []

        for operation in plan["operations"]:

            status = execute_operation(operation)

            results.append({
                "operation": operation,
                "status": status
            })

        save_execution_report(
            user_task,
            plan,
            results,
            "SUCCESS"
        )

        print("\n====================================")
        print(" WORKFLOW COMPLETED")
        print("====================================")

    except Exception as error:

        print("\nWORKFLOW ERROR:")
        print(error)


if __name__ == "__main__":
    main()
