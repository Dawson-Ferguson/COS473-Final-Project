
import numpy as np
from astropy.io import fits
from scipy.ndimage import convolve, zoom

input_path = "JWST_Mosaics\mastDownload\JWST\jw01058-o315_t007_nircam_f140m-gdhs60\jw01058-o315_t007_nircam_f140m-gdhs60_i2d.fits"
output_path = "degraded.fits"

with fits.open(input_path) as hdul:
    image = np.asarray(hdul["SCI"].data, dtype=np.float32)
    header = hdul["SCI"].header.copy()

# Replace invalid pixels for this simple test
finite = image[np.isfinite(image)]

if finite.size == 0:
    raise ValueError("Image has no valid pixels")

median = np.median(finite)
image = np.nan_to_num(image, nan=median, posinf=median, neginf=median)

# Normalize
scale = np.std(image)

if scale == 0:
    raise ValueError("Image has zero variation")

image = (image - median) / scale

# Blur
kernel = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float32)

kernel /= kernel.sum()

blurred = convolve(image, kernel, mode="reflect")

# Downsample and add noise
small = zoom(blurred, 0.5, order=1)

noisy = small + np.random.normal(
    0, 0.02, small.shape
)

# Upsample
degraded = zoom(noisy, 2, order=3)

degraded = degraded[:image.shape[0], :image.shape[1]]

if degraded.shape != image.shape:
    degraded = np.pad(
        degraded,
        (
            (0, image.shape[0] - degraded.shape[0]),
            (0, image.shape[1] - degraded.shape[1])
        ),
        mode="edge"
    )

# Restore original scale
degraded = degraded * scale + median

fits.PrimaryHDU(
    degraded.astype(np.float32),
    header=header
).writeto(output_path, overwrite=True)

print("Degraded image saved:", output_path)
