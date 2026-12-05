
from pathlib import Path
from astroquery.mast import Observations
from astropy.table import unique, vstack
from astropy.io import fits
import numpy as np
import csv
import random

# ==========================================
# 1. SETTINGS
# ==========================================

OUTPUT_DIR = Path("JWST_Dataset")
TRAIN_DIR = OUTPUT_DIR / "Training"
TEST_DIR = OUTPUT_DIR / "Testing"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

MAX_OBSERVATIONS = 1000
MAX_DOWNLOADS = 1000

TEST_PERCENTAGE = 0.30
RANDOM_SEED = 42

TARGETS = []

MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"

# ==========================================
# 2. QUERY MAST
# ==========================================

if TARGETS:

    results = []

    for target in TARGETS:

        print(f"Querying target: {target}")

        result = Observations.query_criteria(
            obs_collection="JWST",
            dataproduct_type="image",
            calib_level=3,
            dataRights="PUBLIC",
            target_name=target
        )

        if len(result) > 0:
            results.append(result)

    observations = vstack(results) if results else None

else:

    observations = Observations.query_criteria(
        obs_collection="JWST",
        dataproduct_type="image",
        calib_level=3,
        dataRights="PUBLIC"
    )

if observations is None or len(observations) == 0:
    raise RuntimeError("No JWST observations found.")

print("Observations found:", len(observations))

if MAX_OBSERVATIONS > 0:
    observations = observations[:MAX_OBSERVATIONS]

# ==========================================
# 3. SPLIT BY ASTRONOMICAL TARGET
# ==========================================

target_names = sorted(set(
    str(name).strip()
    for name in observations["target_name"]
    if str(name).strip()
    and str(name).strip().lower() != "nan"
))

if len(target_names) < 2:
    raise RuntimeError("At least two targets are required.")

random.Random(RANDOM_SEED).shuffle(target_names)

test_target_count = max(
    1,
    round(len(target_names) * TEST_PERCENTAGE)
)

test_targets = set(target_names[:test_target_count])
train_targets = set(target_names[test_target_count:])

train_observations = observations[
    [
        str(name).strip() in train_targets
        for name in observations["target_name"]
    ]
]

test_observations = observations[
    [
        str(name).strip() in test_targets
        for name in observations["target_name"]
    ]
]

print("Training targets:", len(train_targets))
print("Testing targets:", len(test_targets))

# ==========================================
# 4. RETRIEVE MOSAICS
# ==========================================

def get_mosaics(obs):

    products = Observations.get_product_list(obs)

    if len(products) == 0:
        return products

    mosaics = products[
        [
            str(name).lower().endswith("_i2d.fits")
            for name in products["productFilename"]
        ]
    ]

    mosaics = unique(mosaics, keys="dataURI")

    # Sort for consistent selection between runs
    mosaics.sort("dataURI")

    # Add target names to product metadata
    if "target_name" not in mosaics.colnames:

        target_map = {
            str(row["obs_id"]): str(row["target_name"])
            for row in obs
        }

        mosaics["target_name"] = [
            target_map.get(str(obs_id), "")
            for obs_id in mosaics["obs_id"]
        ]

    return mosaics


train_mosaics = get_mosaics(train_observations)
test_mosaics = get_mosaics(test_observations)

print("Training mosaics found:", len(train_mosaics))
print("Testing mosaics found:", len(test_mosaics))

# ==========================================
# 5. LIMIT DOWNLOADS
# ==========================================

if MAX_DOWNLOADS > 0:

    train_limit = round(
        MAX_DOWNLOADS * (1 - TEST_PERCENTAGE)
    )

    test_limit = MAX_DOWNLOADS - train_limit

    train_mosaics = train_mosaics[:train_limit]
    test_mosaics = test_mosaics[:test_limit]

print("Training mosaics selected:", len(train_mosaics))
print("Testing mosaics selected:", len(test_mosaics))

# ==========================================
# 6. VERIFY EXISTING FITS FILES
# ==========================================

def is_valid_fits(path):

    try:

        with fits.open(
            path,
            memmap=True,
            lazy_load_hdus=False
        ) as hdul:

            hdu = None

            if "SCI" in hdul and hdul["SCI"].data is not None:
                hdu = hdul["SCI"]

            else:

                for item in hdul:

                    if (
                        item.data is not None
                        and np.ndim(item.data) == 2
                    ):
                        hdu = item
                        break

            if hdu is None:
                return False

            data = hdu.data

            if data.ndim != 2:
                return False

            if data.size == 0:
                return False

            # Check a sample of the image pixels
            sample = data[::max(1, data.shape[0] // 100),
                          ::max(1, data.shape[1] // 100)]

            if not np.isfinite(sample).any():
                return False

        return True

    except Exception:
        return False


def find_existing_file(directory, filename):

    for path in directory.rglob(filename):

        if is_valid_fits(path):
            return path

        # Remove incomplete or corrupted files
        print("Removing incomplete file:", path)
        path.unlink(missing_ok=True)

    return None

# ==========================================
# 7. SAVE DOWNLOAD MANIFEST
# ==========================================

progress = {}


def save_manifest():

    with open(
        MANIFEST_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Split",
            "Target",
            "Filename",
            "Data URI",
            "Status",
            "Local Path"
        ])

        for split, mosaics in [
            ("Training", train_mosaics),
            ("Testing", test_mosaics)
        ]:

            for product in mosaics:

                uri = str(product["dataURI"])
                key = (split, uri)

                status, local_path = progress.get(
                    key,
                    ("PENDING", "")
                )

                writer.writerow([
                    split,
                    str(product["target_name"]),
                    str(product["productFilename"]),
                    uri,
                    status,
                    local_path
                ])

        file.flush()


# ==========================================
# 8. RESUMABLE DOWNLOAD FUNCTION
# ==========================================

def download_split(mosaics, split_dir, split_name):

    print(f"\nStarting {split_name} downloads...")

    for index, product in enumerate(mosaics):

        filename = str(product["productFilename"])
        uri = str(product["dataURI"])

        key = (split_name, uri)

        print(
            f"\n[{index + 1}/{len(mosaics)}] {filename}"
        )

        # Check whether file already exists and is valid
        existing = find_existing_file(
            split_dir,
            filename
        )

        if existing is not None:

            print("Already downloaded. Skipping.")

            progress[key] = (
                "COMPLETE",
                str(existing)
            )

            save_manifest()
            continue

        print("Downloading:", filename)

        try:

            # Download one product at a time
            result = Observations.download_products(
                mosaics[index:index + 1],
                download_dir=str(split_dir)
            )

            if len(result) > 0:

                local_path = str(result["Local Path"][0])

                downloaded_path = Path(local_path)

                # Verify actual downloaded file
                if (
                    downloaded_path.exists()
                    and is_valid_fits(downloaded_path)
                ):

                    print("Download verified.")

                    progress[key] = (
                        "COMPLETE",
                        str(downloaded_path)
                    )

                else:

                    print("Download failed verification.")

                    if downloaded_path.exists():
                        downloaded_path.unlink()

                    progress[key] = (
                        "FAILED",
                        ""
                    )

            else:

                print("No download result returned.")

                progress[key] = (
                    "FAILED",
                    ""
                )

        except KeyboardInterrupt:

            print("\nDownload interrupted by user.")

            progress[key] = (
                "INTERRUPTED",
                ""
            )

            save_manifest()
            return False

        except Exception as error:

            print("Download error:", error)

            progress[key] = (
                "FAILED",
                ""
            )

        # Save progress after every image
        save_manifest()

    return True


# ==========================================
# 9. DOWNLOAD TRAINING DATA
# ==========================================

try:

    completed = download_split(
        train_mosaics,
        TRAIN_DIR,
        "Training"
    )

    if completed:

        # ==================================
        # 10. DOWNLOAD TESTING DATA
        # ==================================

        download_split(
            test_mosaics,
            TEST_DIR,
            "Testing"
        )

except KeyboardInterrupt:

    print("\nProgram interrupted.")

finally:

    save_manifest()

    print("\nManifest saved:", MANIFEST_PATH)

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

training_complete = sum(
    1 for key, value in progress.items()
    if key[0] == "Training" and value[0] == "COMPLETE"
)

testing_complete = sum(
    1 for key, value in progress.items()
    if key[0] == "Testing" and value[0] == "COMPLETE"
)

print("\n========== DOWNLOAD SUMMARY ==========")

print(
    f"Training: {training_complete}/{len(train_mosaics)}"
)

print(
    f"Testing: {testing_complete}/{len(test_mosaics)}"
)

print("Dataset directory:", OUTPUT_DIR)
print("======================================")
