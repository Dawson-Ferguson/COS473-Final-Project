
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from astropy.io import fits
from scipy.ndimage import convolve, zoom


print("RUNNING MODEL FILE:", Path(__file__).resolve())


# ==========================================
# 1. FITS LOADING AND NORMALIZATION
# ==========================================

def load_fits(path):

    with fits.open(path, memmap=False) as hdul:

        hdu = None

        if "SCI" in hdul:
            candidate = hdul["SCI"]

            if candidate.data is not None and np.ndim(candidate.data) == 2:
                hdu = candidate

        if hdu is None:
            hdu = next(
                (
                    h for h in hdul
                    if h.data is not None and np.ndim(h.data) == 2
                ),
                None
            )

        if hdu is None:
            raise ValueError("No 2D image found.")

        image = np.asarray(hdu.data, dtype=np.float32).copy()
        header = hdu.header.copy()

    return image, header


def normalize(image):

    finite = image[np.isfinite(image)]

    if finite.size == 0:
        raise ValueError("Image contains no valid pixels.")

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

    normalized = (image - median) / scale

    return normalized.astype(np.float32), median, scale


# ==========================================
# 2. DEGRADATION
# ==========================================

def degrade_image(image, rng=None):

    if rng is None:
        noise = np.random.normal
    else:
        noise = rng.normal

    kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32)

    kernel /= kernel.sum()

    blurred = convolve(
        image,
        kernel,
        mode="reflect"
    )

    small = zoom(
        blurred,
        0.5,
        order=1
    )

    noisy = small + noise(
        0,
        0.02,
        small.shape
    ).astype(np.float32)

    degraded = zoom(
        noisy,
        2,
        order=3
    )

    height, width = image.shape

    degraded = degraded[:height, :width]

    if degraded.shape != image.shape:

        degraded = np.pad(
            degraded,
            (
                (0, max(0, height - degraded.shape[0])),
                (0, max(0, width - degraded.shape[1]))
            ),
            mode="edge"
        )

    return degraded.astype(np.float32)


# ==========================================
# 3. DATASET
# ==========================================

class JWSTDataset(Dataset):

    def __init__(
        self,
        data_dir,
        patch_size=256,
        samples=4000,
        training=True
    ):

        self.files = []
        self.patch_size = patch_size
        self.samples = samples
        self.training = training

        for path in Path(data_dir).rglob("*_i2d.fits"):

            try:

                image, _ = load_fits(path)

                if (
                    image.ndim == 2
                    and image.shape[0] >= patch_size
                    and image.shape[1] >= patch_size
                    and np.isfinite(image).any()
                ):
                    self.files.append(path)

            except Exception as e:
                print(f"Skipping {path.name}: {e}")

        print(
            f"Usable {'training' if training else 'validation'} images:",
            len(self.files)
        )

        if not self.files:
            raise ValueError(f"No usable FITS images found in {data_dir}")

    def __len__(self):
        return self.samples

    def __getitem__(self, index):

        size = self.patch_size

        # Validation samples must be repeatable.
        if self.training:
            rng = np.random.default_rng()
            path = random.choice(self.files)
        else:
            rng = np.random.default_rng(index + 12345)
            path = self.files[index % len(self.files)]

        image, _ = load_fits(path)

        image, _, _ = normalize(image)

        if (
            image.shape[0] < size
            or image.shape[1] < size
        ):
            raise RuntimeError("Image is smaller than the patch size.")

        # Align patch coordinates to the 2x downsampling grid.
        # This makes training degradation match full-image degradation.

        max_y = (image.shape[0] - size) // 2
        max_x = (image.shape[1] - size) // 2

        y = 2 * int(rng.integers(0, max_y + 1))
        x = 2 * int(rng.integers(0, max_x + 1))

        target = image[
            y:y + size,
            x:x + size
        ].copy()

        if self.training:

            target = np.rot90(
                target,
                rng.integers(0, 4)
            )

            if rng.random() > 0.5:
                target = np.fliplr(target)

            target = target.copy()

        degraded = degrade_image(target, rng)

        return (
            torch.from_numpy(degraded.copy()).float().unsqueeze(0),
            torch.from_numpy(target.copy()).float().unsqueeze(0)
        )


# ==========================================
# 4. U-NET
# ==========================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc1 = ConvBlock(1, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)

        self.middle = ConvBlock(256, 512)

        self.dec4 = ConvBlock(512 + 256, 256)
        self.dec3 = ConvBlock(256 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 64)
        self.dec1 = ConvBlock(64 + 32, 32)

        self.output = nn.Conv2d(32, 1, 1)

        # Small nonzero initialization allows gradients
        # to reach the entire network from the beginning.
        nn.init.normal_(self.output.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        middle = self.middle(self.pool(e4))

        d4 = F.interpolate(
            middle,
            size=e4.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = F.interpolate(
            d4,
            size=e3.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(
            d3,
            size=e2.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(
            d2,
            size=e1.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return x + self.output(d1)


# ==========================================
# 5. LOSS
# ==========================================

def reconstruction_loss(prediction, target):

    pixel_loss = F.l1_loss(
        prediction,
        target
    )

    pred_x = prediction[:, :, :, 1:] - prediction[:, :, :, :-1]
    target_x = target[:, :, :, 1:] - target[:, :, :, :-1]

    pred_y = prediction[:, :, 1:, :] - prediction[:, :, :-1, :]
    target_y = target[:, :, 1:, :] - target[:, :, :-1, :]

    detail_loss = (
        F.l1_loss(pred_x, target_x)
        +
        F.l1_loss(pred_y, target_y)
    ) / 2.0

    total_loss = pixel_loss + 0.15 * detail_loss

    return total_loss, pixel_loss.detach(), detail_loss.detach()


# ==========================================
# 6. VALIDATION
# ==========================================

def validate(model, loader, device):

    model.eval()

    losses = []
    pixel_losses = []
    detail_losses = []

    with torch.no_grad():

        for inputs, targets in loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)

            loss, pixel, detail = reconstruction_loss(
                outputs,
                targets
            )

            losses.append(loss.item())
            pixel_losses.append(pixel.item())
            detail_losses.append(detail.item())

    return (
        float(np.mean(losses)),
        float(np.mean(pixel_losses)),
        float(np.mean(detail_losses))
    )


# ==========================================
# 7. TRAINING
# ==========================================

def train(
    data_dir,
    val_dir,
    epochs,
    batch_size,
    model_path
):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    model = UNet().to(device)

    train_dataset = JWSTDataset(
        data_dir,
        samples=4000,
        training=True
    )

    val_dataset = JWSTDataset(
        val_dir,
        samples=400,
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    )

    best_val_loss = float("inf")
    patience = 6
    no_improvement = 0

    model_path = Path(model_path)

    last_path = model_path.with_name(
        model_path.stem + "_last" + model_path.suffix
    )

    for epoch in range(epochs):

        model.train()

        train_losses = []
        pixel_losses = []
        detail_losses = []

        for batch_index, (inputs, targets) in enumerate(train_loader):

            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)

            loss, pixel, detail = reconstruction_loss(
                outputs,
                targets
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_losses.append(loss.item())
            pixel_losses.append(pixel.item())
            detail_losses.append(detail.item())

            if (batch_index + 1) % 50 == 0:

                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Batch {batch_index + 1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.6f}"
                )

        train_loss = float(np.mean(train_losses))

        val_loss, val_pixel, val_detail = validate(
            model,
            val_loader,
            device
        )

        scheduler.step(val_loss)

        learning_rate = optimizer.param_groups[0]["lr"]

        print("\n" + "=" * 55)
        print(f"EPOCH {epoch + 1}/{epochs}")
        print(f"Training loss:       {train_loss:.6f}")
        print(f"Training pixel loss: {np.mean(pixel_losses):.6f}")
        print(f"Training detail loss:{np.mean(detail_losses):.6f}")
        print(f"Validation loss:     {val_loss:.6f}")
        print(f"Validation pixel:    {val_pixel:.6f}")
        print(f"Validation detail:   {val_detail:.6f}")
        print(f"Learning rate:       {learning_rate:.8f}")

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss
        }

        torch.save(checkpoint, last_path)

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            no_improvement = 0

            torch.save(checkpoint, model_path)

            print("New best model saved:", model_path)

        else:

            no_improvement += 1

            print(
                "No validation improvement:",
                no_improvement,
                "/",
                patience
            )

        print("Best validation loss:", best_val_loss)
        print("=" * 55)

        if no_improvement >= patience:
            print("\nEarly stopping.")
            break

    print("\nTraining complete.")
    print("Best model:", model_path)
    print("Latest model:", last_path)
    print("Best validation loss:", best_val_loss)


# ==========================================
# 8. ENHANCEMENT
# ==========================================

def enhance(
    model_path,
    input_path,
    output_path,
    tile_size=256,
    overlap=64
):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet().to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    weights = checkpoint.get(
        "model_state_dict",
        checkpoint
    )

    model.load_state_dict(weights)
    model.eval()

    image, header = load_fits(input_path)

    if image.ndim != 2:
        raise ValueError("Input must be a 2D FITS image.")

    # The degradation script stores the original clean-image
    # median and standard deviation in the FITS header.
    if "NORMMED" not in header or "NORMSCL" not in header:
        raise ValueError(
            "Missing NORMMED/NORMSCL in input FITS header. "
            "Regenerate degraded.fits using the supplied Degraded.py."
        )

    median = float(header["NORMMED"])
    scale = float(header["NORMSCL"])

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid normalization scale in FITS header.")

    normalized = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).astype(np.float32)

    height, width = normalized.shape

    if tile_size % 16 != 0:
        raise ValueError("Tile size must be divisible by 16.")

    if overlap < 0 or overlap >= tile_size:
        raise ValueError("Invalid overlap.")

    stride = tile_size - overlap

    pad_height = max(0, tile_size - height)
    pad_width = max(0, tile_size - width)

    padded = np.pad(
        normalized,
        ((0, pad_height), (0, pad_width)),
        mode="reflect" if min(height, width) > 1 else "edge"
    )

    padded_height, padded_width = padded.shape

    y_positions = list(
        range(0, max(1, padded_height - tile_size + 1), stride)
    )

    x_positions = list(
        range(0, max(1, padded_width - tile_size + 1), stride)
    )

    if y_positions[-1] != padded_height - tile_size:
        y_positions.append(padded_height - tile_size)

    if x_positions[-1] != padded_width - tile_size:
        x_positions.append(padded_width - tile_size)

    output_sum = np.zeros(padded.shape, dtype=np.float32)
    weight_sum = np.zeros(padded.shape, dtype=np.float32)

    window_1d = np.hanning(tile_size).astype(np.float32)
    window = np.outer(window_1d, window_1d)
    window = np.maximum(window, 1e-3)

    with torch.no_grad():

        for y in y_positions:

            for x in x_positions:

                tile = padded[
                    y:y + tile_size,
                    x:x + tile_size
                ]

                tensor = torch.from_numpy(
                    tile.copy()
                ).float().unsqueeze(0).unsqueeze(0).to(device)

                prediction = model(tensor)

                prediction = (
                    prediction[0, 0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                output_sum[
                    y:y + tile_size,
                    x:x + tile_size
                ] += prediction * window

                weight_sum[
                    y:y + tile_size,
                    x:x + tile_size
                ] += window

    enhanced = output_sum / np.maximum(weight_sum, 1e-8)
    enhanced = enhanced[:height, :width]

    difference = enhanced - normalized

    print("\nENHANCEMENT DIAGNOSTICS")
    print("Input standard deviation:", np.std(normalized))
    print("Output standard deviation:", np.std(enhanced))
    print("Mean absolute change:", np.mean(np.abs(difference)))
    print("Median absolute change:", np.median(np.abs(difference)))
    print("Difference percentiles:",
          np.percentile(np.abs(difference), [50, 90, 99, 99.9, 100]))

    # Restore the original clean image's pixel scale.
    enhanced = enhanced * scale + median

    header.pop("NORMMED", None)
    header.pop("NORMSCL", None)

    fits.PrimaryHDU(
        enhanced.astype(np.float32),
        header=header
    ).writeto(output_path, overwrite=True)

    print("\nEnhanced image saved:", output_path)
    print("Image dimensions:", image.shape)


# ==========================================
# 9. COMMAND LINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["train", "enhance"]
    )

    parser.add_argument(
        "--data-dir",
        default="JWST_Dataset/Training"
    )

    parser.add_argument(
        "--val-dir",
        default="JWST_Dataset/Testing"
    )

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model", default="jwst_unet_v4.pth")
    parser.add_argument("--input")
    parser.add_argument("--output", default="enhanced.fits")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)

    args = parser.parse_args()

    if args.mode == "train":

        train(
            args.data_dir,
            args.val_dir,
            args.epochs,
            args.batch_size,
            args.model
        )

    else:

        if not args.input:
            parser.error("--input is required for enhancement.")

        enhance(
            args.model,
            args.input,
            args.output,
            args.tile_size,
            args.overlap
        )


if __name__ == "__main__":
    main()
