
from pathlib import Path
import json

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "PREPROCESSED"

CONFIG_FILE = Path(__file__).resolve().parent / "band_config.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NODATA_VALUE = -9999.0

REQUIRED_BANDS = ["GREEN", "RED", "NIR", "SWIR"]


# ==========================================
# LOAD BAND CONFIGURATION
# ==========================================

def load_band_config():

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Band configuration file not found: {CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        band_config = json.load(f)

    for band in REQUIRED_BANDS:
        if band not in band_config:
            raise ValueError(f"Missing band configuration: {band}")

    return band_config


# ==========================================
# VALIDATE INPUT BANDS
# ==========================================

def validate_bands(band_config):

    datasets = {}

    for band_name in REQUIRED_BANDS:

        file_path = DATA_DIR / band_config[band_name]

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing {band_name} file: {file_path}"
            )

        src = rasterio.open(file_path)

        if src.count != 1:
            src.close()
            raise ValueError(
                f"{file_path.name} contains {src.count} bands. "
                "This module expects one band per file."
            )

        if src.crs is None:
            src.close()
            raise ValueError(
                f"Missing CRS in {file_path.name}"
            )

        if src.transform.is_identity:
            src.close()
            raise ValueError(
                f"Missing geotransform in {file_path.name}"
            )

        datasets[band_name] = src

    reference = datasets["GREEN"]

    for band_name, src in datasets.items():

        aligned = (
            src.width == reference.width
            and src.height == reference.height
            and src.crs == reference.crs
            and src.transform == reference.transform
        )

        if not aligned:

            for dataset in datasets.values():
                dataset.close()

            raise ValueError(
                f"{band_name} is not spatially aligned "
                "with GREEN. Run a separate resampling "
                "workflow before stacking."
            )

    return datasets


# ==========================================
# CREATE MULTIBAND GEOTIFF
# ==========================================

def create_stack(datasets):

    reference = datasets["GREEN"]

    profile = reference.profile.copy()

    profile.update(
        driver="GTiff",
        count=4,
        dtype="float32",
        nodata=NODATA_VALUE,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER"
    )

    output_path = OUTPUT_DIR / "LISS3_MULTIBAND_STACK.tif"

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as destination:

        for index, band_name in enumerate(
            REQUIRED_BANDS, start=1
        ):

            src = datasets[band_name]

            data = src.read(
                1,
                masked=True
            )

            array = np.asarray(
                data.filled(NODATA_VALUE),
                dtype=np.float32
            )

            array[~np.isfinite(array)] = NODATA_VALUE

            destination.write(array, index)

            destination.set_band_description(
                index, band_name
            )

            print(f"Stacked: {band_name}")

    return output_path


# ==========================================
# CREATE FALSE COLOUR COMPOSITE
# ==========================================

def create_false_colour():

    stack_path = OUTPUT_DIR / "LISS3_MULTIBAND_STACK.tif"

    output_path = OUTPUT_DIR / "LISS3_FALSE_COLOUR.tif"

    with rasterio.open(stack_path) as src:

        profile = src.profile.copy()

        profile.update(
            count=3,
            dtype="float32",
            nodata=NODATA_VALUE
        )

        # False colour: R=NIR, G=RED, B=GREEN

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:

            for output_band, source_band in enumerate(
                [3, 2, 1], start=1
            ):

                data = src.read(
                    source_band,
                    masked=True
                )

                array = np.asarray(
                    data.filled(NODATA_VALUE),
                    dtype=np.float32
                )

                array[~np.isfinite(array)] = NODATA_VALUE

                dst.write(array, output_band)

            dst.set_band_description(1, "NIR")
            dst.set_band_description(2, "RED")
            dst.set_band_description(3, "GREEN")

    print("False colour GeoTIFF created.")

    return output_path


# ==========================================
# CREATE QUICKLOOK PNG
# ==========================================

def create_quicklook():

    stack_path = OUTPUT_DIR / "LISS3_MULTIBAND_STACK.tif"

    with rasterio.open(stack_path) as src:

        scale = min(
            1,
            2000 / src.width,
            2000 / src.height
        )

        height = max(1, int(src.height * scale))
        width = max(1, int(src.width * scale))

        image = src.read(
            [3, 2, 1],
            out_shape=(3, height, width),
            masked=True,
            resampling=rasterio.enums.Resampling.average
        )

    rgb = np.zeros(
        (height, width, 3),
        dtype=np.float32
    )

    for index in range(3):

        band = image[index].astype(np.float32)

        valid = band.compressed()

        if valid.size == 0:
            raise ValueError(
                "No valid pixels in false colour image."
            )

        low, high = np.percentile(
            valid, [2, 98]
        )

        if high <= low:
            raise ValueError(
                "Invalid display stretch."
            )

        rgb[:, :, index] = np.clip(
            (band.filled(low) - low) / (high - low),
            0,
            1
        )

    output_path = OUTPUT_DIR / "LISS3_FALSE_COLOUR.png"

    plt.figure(figsize=(12, 10))

    plt.imshow(rgb)

    plt.title(
        "Resourcesat-2 LISS-3 False Colour Composite"
    )

    plt.axis("off")

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Quicklook PNG created.")

    return output_path


# ==========================================
# MAIN PREPROCESSING AGENT
# ==========================================

def main():

    print("\n================================")
    print(" LISS-3 PREPROCESSING AGENT")
    print("================================")

    datasets = {}

    try:

        print("\nLoading band configuration...")

        band_config = load_band_config()

        print("\nValidating satellite bands...")

        datasets = validate_bands(band_config)

        print("All four bands are spatially aligned.")

        print("\nCreating multiband raster...")

        stack = create_stack(datasets)

        print("\nCreating false colour composite...")

        false_colour = create_false_colour()

        print("\nCreating quicklook...")

        quicklook = create_quicklook()

        report = {
            "satellite": "Resourcesat-2",
            "sensor": "LISS-3",
            "input_bands": band_config,
            "stack": str(stack),
            "false_colour": str(false_colour),
            "quicklook": str(quicklook),
            "status": "SUCCESS"
        }

        report_path = (
            OUTPUT_DIR / "PREPROCESSING_REPORT.json"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(report, f, indent=4)

        print("\n================================")
        print(" PREPROCESSING COMPLETED")
        print("================================")

        print("Multiband:", stack)
        print("False colour:", false_colour)
        print("Quicklook:", quicklook)

    except Exception as error:

        print("\nPREPROCESSING FAILED")
        print("Reason:", error)
        raise

    finally:

        for dataset in datasets.values():
            dataset.close()


if __name__ == "__main__":
    main()
