
from pathlib import Path
from astroquery.mast import Observations
from astropy.table import unique, vstack
import csv
import random

# Output folders
OUTPUT_DIR = Path("JWST_Dataset")
TRAIN_DIR = OUTPUT_DIR / "Training"
TEST_DIR = OUTPUT_DIR / "Testing"

TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

# Settings
MAX_OBSERVATIONS = 100
MAX_DOWNLOADS = 10
TEST_PERCENTAGE = 0.30
RANDOM_SEED = 42

# Optional target names
TARGETS = []


# -----------------------------------
# Query MAST
# -----------------------------------

if TARGETS:
    results = []

    for target in TARGETS:
        result = Observations.query_criteria(
            obs_collection="JWST",
            dataproduct_type="image",
            calib_level=3,
            dataRights="PUBLIC",
            target_name=target
        )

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

# Limit observations
if MAX_OBSERVATIONS > 0:
    observations = observations[:MAX_OBSERVATIONS]


# -----------------------------------
# Split by astronomical target
# -----------------------------------

target_names = sorted(set(
    str(name).strip()
    for name in observations["target_name"]
    if str(name).strip() and str(name).strip().lower() != "nan"
))

if len(target_names) < 2:
    raise RuntimeError(
        "At least two distinct targets are needed "
        "for a target-independent training/testing split."
    )

random.Random(RANDOM_SEED).shuffle(target_names)

test_target_count = max(
    1,
    round(len(target_names) * TEST_PERCENTAGE)
)

test_targets = set(target_names[:test_target_count])
train_targets = set(target_names[test_target_count:])

train_observations = observations[
    [str(name).strip() in train_targets
     for name in observations["target_name"]]
]

test_observations = observations[
    [str(name).strip() in test_targets
     for name in observations["target_name"]]
]

print("Training targets:", len(train_targets))
print("Testing targets:", len(test_targets))


# -----------------------------------
# Retrieve and filter mosaics
# -----------------------------------

def get_mosaics(obs):

    products = Observations.get_product_list(obs)

    mosaics = products[
        [
            str(name).lower().endswith("_i2d.fits")
            for name in products["productFilename"]
        ]
    ]

    return unique(mosaics, keys="dataURI")


train_mosaics = get_mosaics(train_observations)
test_mosaics = get_mosaics(test_observations)

print("Training mosaics found:", len(train_mosaics))
print("Testing mosaics found:", len(test_mosaics))


# -----------------------------------
# Limit total downloads
# -----------------------------------

if MAX_DOWNLOADS > 0:

    train_limit = round(MAX_DOWNLOADS * (1 - TEST_PERCENTAGE))
    test_limit = MAX_DOWNLOADS - train_limit

    train_mosaics = train_mosaics[:train_limit]
    test_mosaics = test_mosaics[:test_limit]


print("Training mosaics selected:", len(train_mosaics))
print("Testing mosaics selected:", len(test_mosaics))


# -----------------------------------
# Download training data
# -----------------------------------

if len(train_mosaics) > 0:

    print("\nDownloading training images...")

    train_downloads = Observations.download_products(
        train_mosaics,
        download_dir=str(TRAIN_DIR)
    )

    print(train_downloads)

else:
    print("No training mosaics found.")


# -----------------------------------
# Download testing data
# -----------------------------------

if len(test_mosaics) > 0:

    print("\nDownloading testing images...")

    test_downloads = Observations.download_products(
        test_mosaics,
        download_dir=str(TEST_DIR)
    )

    print(test_downloads)

else:
    print("No testing mosaics found.")


# -----------------------------------
# Save metadata manifest
# -----------------------------------

with open(
    OUTPUT_DIR / "manifest.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Split",
        "Target",
        "Filename",
        "Data URI"
    ])

    for split, mosaics in [
        ("Training", train_mosaics),
        ("Testing", test_mosaics)
    ]:

        for product in mosaics:

            writer.writerow([
                split,
                product["target_name"] if "target_name" in mosaics.colnames else "",
                product["productFilename"],
                product["dataURI"]
            ])

print("\nDataset download complete.")
print("Training images:", len(train_mosaics))
print("Testing images:", len(test_mosaics))
