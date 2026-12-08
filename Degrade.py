
import numpy as np
from astropy.io import fits
from scipy.ndimage import convolve, zoom

input_path = r"JWST_Dataset\Training\mastDownload\JWST\jw01014-a3001_t002_fgs_clear\jw01014-a3001_t002_fgs_clear_i2d.fits"
output_path = "degraded.fits"

# Load original FITS image
with fits.open(input_path) as hdul:
    image = np.asarray(hdul["SCI"].data, dtype=np.float32)
    header = hdul["SCI"].header.copy()

# Find valid pixels
finite = image[np.isfinite(image)]

if finite.size == 0:
    raise ValueError("Image contains no valid pixels.")

# Normalize using original image statistics
median = float(np.median(finite))
scale = float(np.std(finite))

if not np.isfinite(scale) or scale < 1e-8:
    raise ValueError("Image has zero or invalid variation.")

image = np.nan_to_num(
    image,
    nan=median,
    posinf=median,
    neginf=median
)

normalized = ((image - median) / scale).astype(np.float32)

# Make dimensions even so 2x downsampling has consistent alignment.
height, width = normalized.shape

pad_height = height % 2
pad_width = width % 2

working = np.pad(
    normalized,
    ((0, pad_height), (0, pad_width)),
    mode="edge"
)

# Apply the same blur used during training.
kernel = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float32)

kernel /= kernel.sum()

blurred = convolve(
    working,
    kernel,
    mode="reflect"
)

# Downsample.
small = zoom(
    blurred,
    0.5,
    order=1
)

# Add noise.
noisy = small + np.random.normal(
    0,
    0.02,
    small.shape
).astype(np.float32)

# Upsample.
degraded = zoom(
    noisy,
    2,
    order=3
)

# Restore the original dimensions.
degraded = degraded[:height, :width]

# Downsample
small = zoom(
    blurred,
    0.5,
    order=1
)

# Add noise
noisy = small + np.random.normal(
    0,
    0.02,
    small.shape
).astype(np.float32)

# Upsample
degraded = zoom(
    noisy,
    2,
    order=3
)

height, width = normalized.shape

degraded = degraded[:height, :width]

# Correct dimensions if necessary
if degraded.shape != normalized.shape:
    degraded = np.pad(
        degraded,
        (
            (0, max(0, height - degraded.shape[0])),
            (0, max(0, width - degraded.shape[1]))
        ),
        mode="edge"
    )

# Store original normalization values
header["NORMMED"] = median
header["NORMSCL"] = scale

# Save normalized degraded image.
# Do NOT restore the original pixel scale here.
fits.PrimaryHDU(
    degraded.astype(np.float32),
    header=header
).writeto(
    output_path,
    overwrite=True
)

print("Degraded image saved:", output_path)
print("Original median:", median)
print("Original standard deviation:", scale)
print("Degraded standard deviation:", np.std(degraded))
print("Image dimensions:", degraded.shape)
