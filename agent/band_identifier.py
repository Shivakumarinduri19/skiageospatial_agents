
from pathlib import Path
import json
import csv
import re

import rasterio


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LISS-3 SPECTRAL REFERENCE
# ==========================================

LISS3_REFERENCE = {
    "GREEN": {
        "official_band": "B2",
        "wavelength_um": "0.52-0.59",
        "keywords": ["green", "b2", "band2"]
    },
    "RED": {
        "official_band": "B3",
        "wavelength_um": "0.62-0.68",
        "keywords": ["red", "b3", "band3"]
    },
    "NIR": {
        "official_band": "B4",
        "wavelength_um": "0.77-0.86",
        "keywords": ["nir", "nearinfrared", "b4", "band4"]
    },
    "SWIR": {
        "official_band": "B5",
        "wavelength_um": "1.55-1.70",
        "keywords": ["swir", "b5", "band5"]
    }
}


# ==========================================
# IDENTIFY BAND FROM TEXT
# ==========================================

def identify_from_text(text):

    text = re.sub(r"[^a-z0-9]", "", text.lower())

    matches = []

    for spectral_name, info in LISS3_REFERENCE.items():

        for keyword in info["keywords"]:

            if keyword in text:

                matches.append(spectral_name)
                break

    if len(matches) == 1:
        return matches[0], "FILENAME_OR_METADATA"

    return "UNKNOWN", "NEEDS_VERIFICATION"


# ==========================================
# INSPECT GEOTIFF
# ==========================================

def inspect_file(file_path):

    results = []

    with rasterio.open(file_path) as src:

        tags = src.tags()

        metadata_text = " ".join(
            str(value) for value in tags.values()
        )

        print("\nInspecting:", file_path.name)

        print("Raster dimensions:", src.width, "x", src.height)
        print("Number of bands:", src.count)
        print("CRS:", src.crs)

        for band_number in range(1, src.count + 1):

            description = src.descriptions[band_number - 1]

            band_tags = src.tags(band_number)

            text_to_check = " ".join([
                file_path.stem,
                str(description or ""),
                str(band_tags),
                metadata_text
            ])

            identity, source = identify_from_text(
                text_to_check
            )

            result = {
                "filename": file_path.name,
                "raster_band_number": band_number,
                "description": description or "",
                "spectral_identity": identity,
                "official_liss3_band": "",
                "wavelength_um": "",
                "identification_source": source,
                "verification_status": "UNCONFIRMED",
                "crs": str(src.crs),
                "width": src.width,
                "height": src.height,
                "resolution_x": abs(src.transform.a),
                "resolution_y": abs(src.transform.e)
            }

            if identity != "UNKNOWN":

                reference = LISS3_REFERENCE[identity]

                result["official_liss3_band"] = (
                    reference["official_band"]
                )

                result["wavelength_um"] = (
                    reference["wavelength_um"]
                )

                result["verification_status"] = (
                    "PROVISIONAL_MATCH"
                )

            results.append(result)

            print(
                f"Band {band_number}: {identity} "
                f"({source})"
            )

    return results


# ==========================================
# MAIN BAND IDENTIFICATION AGENT
# ==========================================

def main():

    print("\n======================================")
    print(" GEOSPATIAL AI AGENT")
    print(" LISS-3 BAND IDENTIFICATION")
    print("======================================")

    files = sorted(DATA_DIR.glob("*.tif"))
    files += sorted(DATA_DIR.glob("*.tiff"))

    if not files:

        print("\nNo GeoTIFF files found.")
        return

    all_results = []

    for file_path in files:

        try:

            results = inspect_file(file_path)
            all_results.extend(results)

        except Exception as error:

            print("ERROR:", file_path.name, error)

    # ==================================
    # SAVE BAND INVENTORY
    # ==================================

    csv_path = OUTPUT_DIR / "LISS3_BAND_INVENTORY.csv"

    if all_results:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=all_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(all_results)

    # ==================================
    # SAVE JSON
    # ==================================

    report = {
        "satellite": "Resourcesat-2",
        "sensor": "LISS-3",
        "spectral_reference": LISS3_REFERENCE,
        "total_files": len(files),
        "total_raster_bands": len(all_results),
        "identified_bands": all_results,
        "note": (
            "Filename and metadata matches are provisional. "
            "Verify using original product metadata."
        )
    }

    json_path = OUTPUT_DIR / "LISS3_BAND_INVENTORY.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    print("\n======================================")
    print(" BAND IDENTIFICATION COMPLETED")
    print("======================================")

    print("Total files:", len(files))
    print("Total raster bands:", len(all_results))

    print("\nCSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
