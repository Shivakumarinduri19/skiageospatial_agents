
from pathlib import Path
import json
import os
from urllib.parse import urlparse
import ollama


def get_ollama_client():
    host = os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    parsed = urlparse(host if "://" in host else f"http://{host}")
    is_local = (parsed.hostname or "").lower() in ("127.0.0.1", "localhost", "::1")
    return ollama.Client(host=host, trust_env=not is_local)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# CHANGE THIS to a model shown by: ollama list
MODEL_NAME = "qwen3:4b"

REPORT_FILES = [
    "LISS3_INSPECTION.json",
    "LISS3_QUALITY_REPORT.json",
    "LISS3_BAND_INVENTORY.json",
    "PREPROCESSED/PREPROCESSING_REPORT.json",
    "NDVI/NDVI_REPORT.json",
    "VECTOR/VECTOR_ANALYSIS_REPORT.json",
    "GEE/GEE_DOWNLOAD_REPORT.json",
    "LULC/LULC_LATEST_REPORT.json",
    "NETWORK/NETWORK_REPORT.json"
]


# ==========================================
# LOAD GEOSPATIAL REPORTS
# ==========================================

def load_reports():

    collected_reports = {}

    for report_name in REPORT_FILES:

        report_path = OUTPUT_DIR / report_name

        if not report_path.exists():

            print("Report not available:", report_name)
            continue

        try:

            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as file:

                collected_reports[report_name] = json.load(file)

            print("Loaded:", report_name)

        except Exception as error:

            print("Could not read:", report_name, error)

    return collected_reports


# ==========================================
# GEOSPATIAL AI SYSTEM INSTRUCTIONS
# ==========================================

SYSTEM_PROMPT = """
You are a Geospatial AI Assistant specializing in:

1. Satellite remote sensing
2. Resourcesat-2 LISS-3 data
3. Raster data processing
4. GIS and spatial analysis
5. Remote sensing quality assessment
6. Satellite image preprocessing

Your responsibilities:

- Understand the supplied geospatial reports.
- Explain satellite data properties.
- Identify missing information.
- Detect potential quality problems.
- Recommend appropriate processing workflows.
- Prepare clear, ordered execution plans.
- Explain the scientific purpose of each operation.

IMPORTANT RULES:

1. Use the supplied reports as the primary evidence.
2. Never invent satellite metadata or band identities.
3. Clearly distinguish confirmed information from assumptions.
4. Do not claim atmospheric or radiometric correction
   has been performed unless the reports establish it.
5. Do not execute commands or modify original satellite data.
6. Do not assume that a missing report means a failed process.
7. Ask for missing information when necessary.

Return answers with these sections:

DATA UNDERSTANDING
DATA QUALITY
POTENTIAL PROBLEMS
RECOMMENDED WORKFLOW
EXECUTION STEPS
EXPECTED OUTPUTS
"""


# ==========================================
# ASK LOCAL OLLAMA MODEL
# ==========================================

def ask_geospatial_ai(reports, user_question):

    report_context = json.dumps(
        reports,
        indent=2,
        default=str
    )

    response = get_ollama_client().chat(

        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    "GEOSPATIAL DATA REPORTS:\n"
                    + report_context
                    + "\n\nUSER REQUEST:\n"
                    + user_question
                )
            }
        ],

        options={
            "temperature": 0.2
        }
    )

    return response["message"]["content"]


# ==========================================
# SAVE AI WORKFLOW PLAN
# ==========================================

def save_plan(answer):

    output_path = OUTPUT_DIR / "AI_WORKFLOW_PLAN.md"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("# Geospatial AI Workflow Plan\n\n")
        file.write(answer)

    print("\nAI plan saved:", output_path)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n====================================")
    print(" GEOSPATIAL AI BRAIN")
    print(" OLLAMA LOCAL MODEL")
    print("====================================")

    print("\nLoading geospatial reports...")

    reports = load_reports()

    if not reports:

        print("\nNo reports available.")
        print("Run the previous inspection modules first.")
        return

    question = """
    Analyze my Resourcesat-2 LISS-3 satellite dataset.

    Explain what is currently known about the data.

    Identify missing information and potential quality issues.

    Prepare a scientifically appropriate next-step workflow
    for remote sensing analysis.

    Do not execute any processing.
    """

    print("\nConnecting to Ollama...")

    try:

        answer = ask_geospatial_ai(
            reports,
            question
        )

        print("\n====================================")
        print(" GEOSPATIAL AI ANALYSIS")
        print("====================================\n")

        print(answer)

        save_plan(answer)

    except Exception as error:

        print("\nAI EXECUTION ERROR:")
        print(error)

        print(
            "\nCheck whether Ollama is running, "
            "and whether the configured model is installed."
        )


if __name__ == "__main__":
    main()
