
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
# INSPECT ONE GEOTIFF
# ==========================================

def inspect_raster(file_path):

    results = []

    with rasterio.open(file_path) as src:

        metadata = {
            "filename": file_path.name,
            "width": src.width,
            "height": src.height,
            "band_count": src.count,
            "crs": str(src.crs),
            "transform": tuple(src.transform),
            "resolution_x": abs(src.transform.a),
            "resolution_y": abs(src.transform.e),
            "nodata": src.nodata,
            "dtype": str(src.dtypes[0])
        }

        for band_number in range(1, src.count + 1):

            # Read a representative sample for statistics
            out_height = min(src.height, 1024)
            out_width = min(src.width, 1024)

            image = src.read(
                band_number,
                out_shape=(out_height, out_width),
                masked=True
            )

            image = np.ma.masked_invalid(image)

            if image.count() > 0:

                stats = {
                    "minimum": float(image.min()),
                    "maximum": float(image.max()),
                    "mean": float(image.mean())
                }

            else:

                stats = {
                    "minimum": None,
                    "maximum": None,
                    "mean": None
                }

            results.append({
                **metadata,
                "raster_band": band_number,
                **stats
            })

    return results


# ==========================================
# CHECK SPATIAL ALIGNMENT
# ==========================================

def check_alignment(files):

    reference = None
    alignment_results = []

    for file_path in files:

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

                status = "ALIGNED" if aligned else "NOT ALIGNED"

            alignment_results.append({
                "filename": file_path.name,
                "alignment": status
            })

    return alignment_results


# ==========================================
# MAIN INSPECTION AGENT
# ==========================================

def main():

    print("\n================================")
    print(" GEOSPATIAL AI AGENT")
    print(" RESOURCESAT-2 LISS-3 INSPECTOR")
    print("================================\n")

    files = sorted(DATA_DIR.glob("*.tif"))

    files += sorted(DATA_DIR.glob("*.tiff"))

    if not files:

        print("ERROR: No GeoTIFF files found.")
        print(f"Place your files inside: {DATA_DIR}")
        return

    print(f"Total GeoTIFF files: {len(files)}")

    all_results = []

    for file_path in files:

        print(f"\nInspecting: {file_path.name}")

        try:

            results = inspect_raster(file_path)

            all_results.extend(results)

            print("Inspection completed.")

        except Exception as error:

            print(f"ERROR: {error}")

    alignment = check_alignment(files)

    # Save detailed CSV report
    csv_path = OUTPUT_DIR / "LISS3_INSPECTION.csv"

    if all_results:

        with open(csv_path, "w", newline="", encoding="utf-8") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=all_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(all_results)

    # Save JSON report
    report = {
        "satellite": "Resourcesat-2 LISS-3",
        "total_files": len(files),
        "raster_inspection": all_results,
        "spatial_alignment": alignment
    }

    json_path = OUTPUT_DIR / "LISS3_INSPECTION.json"

    with open(json_path, "w", encoding="utf-8") as f:

        json.dump(report, f, indent=4)

    # Display alignment results
    print("\n================================")
    print(" SPATIAL ALIGNMENT RESULTS")
    print("================================")

    for item in alignment:

        print(
            item["filename"],
            ":", item["alignment"]
        )

    print("\n================================")
    print(" INSPECTION COMPLETED")
    print("================================")

    print(f"\nCSV Report: {csv_path}")
    print(f"JSON Report: {json_path}")


if __name__ == "__main__":
    main()
