
from pathlib import Path
import json
import csv

import numpy as np
import rasterio


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# RASTER QUALITY ASSESSMENT
# ==========================================

def assess_raster(file_path):

    result = {
        "filename": file_path.name,
        "status": "ERROR",
        "width": None,
        "height": None,
        "crs": None,
        "resolution_x": None,
        "resolution_y": None,
        "total_pixels": None,
        "valid_pixels": 0,
        "invalid_pixels": 0,
        "valid_percentage": 0,
        "invalid_percentage": 100,
        "minimum": None,
        "maximum": None,
        "mean": None,
        "constant_raster": None,
        "georeferenced": False,
        "issues": []
    }

    try:

        with rasterio.open(file_path) as src:

            result["width"] = src.width
            result["height"] = src.height
            result["crs"] = str(src.crs) if src.crs else None

            result["resolution_x"] = abs(src.transform.a)
            result["resolution_y"] = abs(src.transform.e)

            result["total_pixels"] = src.width * src.height

            result["georeferenced"] = (
                src.crs is not None
                and not src.transform.is_identity
            )

            if src.crs is None:
                result["issues"].append("Missing CRS")

            if src.transform.is_identity:
                result["issues"].append(
                    "Missing or identity geotransform"
                )

            if src.width == 0 or src.height == 0:
                result["issues"].append("Empty raster")
                return result

            global_min = None
            global_max = None
            total_sum = 0.0
            valid_count = 0

            # Process raster in blocks to reduce memory usage
            for band_number in range(1, src.count + 1):

                for _, window in src.block_windows(band_number):

                    data = src.read(
                        band_number,
                        window=window,
                        masked=True
                    )

                    values = data.compressed()

                    if values.size == 0:
                        continue

                    values = values[np.isfinite(values)]

                    if values.size == 0:
                        continue

                    block_min = float(values.min())
                    block_max = float(values.max())

                    global_min = (
                        block_min if global_min is None
                        else min(global_min, block_min)
                    )

                    global_max = (
                        block_max if global_max is None
                        else max(global_max, block_max)
                    )

                    total_sum += float(
                        np.sum(values, dtype=np.float64)
                    )

                    valid_count += int(values.size)

            total_pixels = (
                src.width * src.height * src.count
            )

            invalid_count = total_pixels - valid_count

            valid_percentage = (
                valid_count / total_pixels * 100
                if total_pixels else 0
            )

            invalid_percentage = (
                invalid_count / total_pixels * 100
                if total_pixels else 100
            )

            result["total_pixels"] = total_pixels
            result["valid_pixels"] = valid_count
            result["invalid_pixels"] = invalid_count

            result["valid_percentage"] = round(
                valid_percentage, 2
            )

            result["invalid_percentage"] = round(
                invalid_percentage, 2
            )

            result["minimum"] = global_min
            result["maximum"] = global_max

            result["mean"] = (
                total_sum / valid_count
                if valid_count else None
            )

            result["constant_raster"] = (
                global_min == global_max
                if global_min is not None else None
            )

            if valid_count == 0:
                result["issues"].append(
                    "No valid pixels found"
                )

            if result["constant_raster"] is True:
                result["issues"].append(
                    "Constant-value raster"
                )

            if invalid_percentage > 50:
                result["issues"].append(
                    "More than 50% invalid pixels"
                )

            if not result["issues"]:
                result["status"] = "PASS"
            else:
                result["status"] = "REVIEW"

    except Exception as error:

        result["issues"].append(str(error))
        result["status"] = "ERROR"

    return result


# ==========================================
# BAND ALIGNMENT ASSESSMENT
# ==========================================

def assess_alignment(files):

    results = []

    reference = None

    for file_path in files:

        try:

            with rasterio.open(file_path) as src:

                current = {
                    "filename": file_path.name,
                    "width": src.width,
                    "height": src.height,
                    "crs": str(src.crs),
                    "transform": tuple(src.transform)
                }

                if reference is None:

                    reference = current
                    status = "REFERENCE"

                else:

                    aligned = (
                        current["width"] == reference["width"]
                        and current["height"] == reference["height"]
                        and current["crs"] == reference["crs"]
                        and current["transform"] == reference["transform"]
                    )

                    status = (
                        "ALIGNED" if aligned
                        else "NOT ALIGNED"
                    )

                results.append({
                    "filename": file_path.name,
                    "alignment": status
                })

        except Exception as error:

            results.append({
                "filename": file_path.name,
                "alignment": "ERROR",
                "error": str(error)
            })

    return results


# ==========================================
# MAIN QA/QC AGENT
# ==========================================

def main():

    print("\n====================================")
    print(" GEOSPATIAL AI AGENT")
    print(" LISS-3 DATA QUALITY ASSESSMENT")
    print("====================================")

    files = sorted(DATA_DIR.glob("*.tif"))
    files += sorted(DATA_DIR.glob("*.tiff"))

    if not files:

        print("\nNo GeoTIFF files found.")
        return

    quality_results = []

    for file_path in files:

        print(f"\nChecking: {file_path.name}")

        result = assess_raster(file_path)

        quality_results.append(result)

        print("Status:", result["status"])
        print("Valid pixels:", result["valid_percentage"], "%")

        if result["issues"]:
            print("Issues:", result["issues"])

    alignment_results = assess_alignment(files)

    # ======================================
    # SAVE CSV REPORT
    # ======================================

    csv_path = OUTPUT_DIR / "LISS3_QUALITY_REPORT.csv"

    with open(
        csv_path, "w",
        newline="",
        encoding="utf-8"
    ) as f:

        fields = [
            "filename",
            "status",
            "width",
            "height",
            "crs",
            "resolution_x",
            "resolution_y",
            "total_pixels",
            "valid_pixels",
            "invalid_pixels",
            "valid_percentage",
            "invalid_percentage",
            "minimum",
            "maximum",
            "mean",
            "constant_raster",
            "georeferenced",
            "issues"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for item in quality_results:

            row = item.copy()
            row["issues"] = "; ".join(row["issues"])

            writer.writerow(row)

    # ======================================
    # SAVE JSON REPORT
    # ======================================

    report = {
        "project": "Resourcesat-2 LISS-3",
        "module": "Data Quality Assessment",
        "total_files": len(files),
        "quality_results": quality_results,
        "alignment_results": alignment_results
    }

    json_path = OUTPUT_DIR / "LISS3_QUALITY_REPORT.json"

    with open(
        json_path, "w",
        encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    passed = sum(
        1 for x in quality_results
        if x["status"] == "PASS"
    )

    review = sum(
        1 for x in quality_results
        if x["status"] == "REVIEW"
    )

    errors = sum(
        1 for x in quality_results
        if x["status"] == "ERROR"
    )

    print("\n====================================")
    print(" QUALITY ASSESSMENT SUMMARY")
    print("====================================")

    print("Total files:", len(files))
    print("Passed:", passed)
    print("Review required:", review)
    print("Errors:", errors)

    print("\nAlignment results:")

    for item in alignment_results:

        print(
            item["filename"],
            ":", item["alignment"]
        )

    print("\nReports saved:")
    print(csv_path)
    print(json_path)

    print("\nQUALITY ASSESSMENT COMPLETED")


if __name__ == "__main__":
    main()
