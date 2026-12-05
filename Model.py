
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from astropy.io import fits
from scipy.ndimage import convolve, zoom


# ==========================================
# 1. IMAGE LOADING AND NORMALIZATION
# ==========================================

def load_fits(path):

    with fits.open(path) as hdul:

        hdu = hdul["SCI"] if "SCI" in hdul else None

        if hdu is None or hdu.data is None:
            hdu = next(
                h for h in hdul
                if h.data is not None and np.ndim(h.data) == 2
            )

        image = np.asarray(hdu.data, dtype=np.float32).copy()
        header = hdu.header.copy()

    return image, header


def normalize(image):

    finite = image[np.isfinite(image)]

    if finite.size == 0:
        raise ValueError("Image contains no valid pixels")

    median = np.median(finite)

    scale = 1.4826 * np.median(
        np.abs(finite - median)
    )

    if scale < 1e-8:
        scale = np.std(finite)

    if scale < 1e-8:
        scale = 1.0

    image = np.nan_to_num(
        image,
        nan=median,
        posinf=median,
        neginf=median
    )

    return (image - median) / scale, median, scale


# ==========================================
# 2. SYNTHETIC IMAGE DEGRADATION
# ==========================================

def degrade_image(image):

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

    noisy = small + np.random.normal(
        0,
        0.02,
        small.shape
    )

    degraded = zoom(
        noisy,
        2,
        order=3
    )

    height, width = image.shape

    degraded = degraded[:height, :width]

    if degraded.shape != image.shape:

        pad_height = height - degraded.shape[0]
        pad_width = width - degraded.shape[1]

        degraded = np.pad(
            degraded,
            (
                (0, max(0, pad_height)),
                (0, max(0, pad_width))
            ),
            mode="edge"
        )

    return degraded.astype(np.float32)


# ==========================================
# 3. TRAINING DATASET
# ==========================================

class JWSTDataset(Dataset):

    def __init__(
        self,
        data_dir,
        patch_size=256,
        samples=4000
    ):

        self.files = []
        self.patch_size = patch_size
        self.samples = samples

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
            f"Usable training images: {len(self.files)}"
        )

        if not self.files:
            raise ValueError(
                "No usable FITS images found."
            )

    def __len__(self):
        return self.samples

    def __getitem__(self, index):

        path = np.random.choice(self.files)

        image, _ = load_fits(path)

        size = self.patch_size

        y = np.random.randint(
            0,
            image.shape[0] - size + 1
        )

        x = np.random.randint(
            0,
            image.shape[1] - size + 1
        )

        target = image[
            y:y + size,
            x:x + size
        ]

        # Replace invalid pixels before augmentation
        finite = target[np.isfinite(target)]

        if finite.size == 0:
            raise ValueError("Patch contains no valid pixels.")

        median_value = np.median(finite)

        target = np.nan_to_num(
            target,
            nan=median_value,
            posinf=median_value,
            neginf=median_value
        )

        # Random rotations and flips
        target = np.rot90(
            target,
            np.random.randint(0, 4)
        )

        if np.random.rand() > 0.5:
            target = np.fliplr(target)

        target = target.copy()

        # Normalize clean target
        target, _, _ = normalize(target)

        # Generate degraded input
        degraded = degrade_image(target)

        input_tensor = torch.from_numpy(
            degraded.copy()
        ).float().unsqueeze(0)

        target_tensor = torch.from_numpy(
            target.copy()
        ).float().unsqueeze(0)

        return input_tensor, target_tensor


# ==========================================
# 4. U-NET MODEL
# ==========================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1
            ),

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

        d4 = self.dec4(
            torch.cat([d4, e4], dim=1)
        )

        d3 = F.interpolate(
            d4,
            size=e3.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d3 = self.dec3(
            torch.cat([d3, e3], dim=1)
        )

        d2 = F.interpolate(
            d3,
            size=e2.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d2 = self.dec2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = F.interpolate(
            d2,
            size=e1.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        d1 = self.dec1(
            torch.cat([d1, e1], dim=1)
        )

        return x + self.output(d1)


# ==========================================
# 5. TRAINING
# ==========================================


def train(
    data_dir,
    epochs,
    batch_size,
    model_path,
    resume=False
):

    # -----------------------------------
    # GPU SETUP
    # -----------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU Memory:",
            round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
            "GB"
        )

        torch.backends.cudnn.benchmark = True

    # -----------------------------------
    # MODEL AND DATASET
    # -----------------------------------

    model = UNet().to(device)

    dataset = JWSTDataset(data_dir)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0002
    )

    loss_function = nn.L1Loss()

    # Mixed precision training for NVIDIA GPUs
    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda")
    )

    start_epoch = 0

    # -----------------------------------
    # RESUME PREVIOUS TRAINING
    # -----------------------------------

    if resume:

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=False
        )

        if "model_state_dict" in checkpoint:

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            start_epoch = checkpoint["epoch"]

            if "scaler_state_dict" in checkpoint:
                scaler.load_state_dict(
                    checkpoint["scaler_state_dict"]
                )

        else:
            model.load_state_dict(checkpoint)

        print(f"Resuming from epoch {start_epoch + 1}")

    # -----------------------------------
    # TRAINING LOOP
    # -----------------------------------

    for epoch in range(start_epoch, epochs):

        model.train()

        total_loss = 0.0

        for batch_index, (inputs, targets) in enumerate(loader):

            # Transfer images to GPU
            inputs = inputs.to(
                device,
                non_blocking=True
            )

            targets = targets.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            with torch.cuda.amp.autocast(
                enabled=(device.type == "cuda")
            ):

                outputs = model(inputs)

                loss = loss_function(
                    outputs,
                    targets
                )

            # Backpropagation with gradient scaling
            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            total_loss += loss.item()

            # Progress display
            if (batch_index + 1) % 50 == 0:

                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Batch {batch_index + 1}/{len(loader)} | "
                    f"Loss: {loss.item():.6f}"
                )

        average_loss = total_loss / len(loader)

        print(
            f"\nEpoch {epoch + 1}/{epochs} "
            f"Average Loss: {average_loss:.6f}"
        )

        # -----------------------------------
        # GPU MEMORY REPORT
        # -----------------------------------

        if device.type == "cuda":

            memory_used = (
                torch.cuda.max_memory_allocated() / 1024**3
            )

            print(
                f"GPU Memory Used: {memory_used:.2f} GB"
            )

            torch.cuda.reset_peak_memory_stats()

        # -----------------------------------
        # SAVE CHECKPOINT
        # -----------------------------------

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "loss": average_loss
            },
            model_path
        )

        print("Checkpoint saved:", model_path)
        print("-" * 50)

    print("Training complete.")


# ==========================================
# 6. IMAGE ENHANCEMENT
# ==========================================

def enhance(model_path, input_path, output_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet().to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    if "model_state_dict" in checkpoint:
        weights = checkpoint["model_state_dict"]
    else:
        weights = checkpoint

    model.load_state_dict(weights)
    model.eval()

    image, header = load_fits(input_path)

    if image.ndim != 2:
        raise ValueError("Input must be a 2D FITS image.")

    height, width = image.shape

    output = np.zeros_like(image)

    tile_size = 256

    with torch.no_grad():

        for y in range(0, height, tile_size):

            for x in range(0, width, tile_size):

                tile = image[
                    y:y + tile_size,
                    x:x + tile_size
                ]

                tile_height, tile_width = tile.shape

                normalized, median, scale = normalize(tile)

                normalized = np.pad(
                    normalized,
                    (
                        (0, tile_size - tile_height),
                        (0, tile_size - tile_width)
                    ),
                    mode="edge"
                )

                tensor = torch.from_numpy(
                    normalized.copy()
                ).float().unsqueeze(0).unsqueeze(0).to(device)

                enhanced = model(tensor)

                enhanced = (
                    enhanced.squeeze().cpu().numpy()
                )

                enhanced = enhanced * scale + median

                output[
                    y:y + tile_height,
                    x:x + tile_width
                ] = enhanced[:tile_height, :tile_width]

    fits.PrimaryHDU(
        output,
        header=header
    ).writeto(
        output_path,
        overwrite=True
    )

    print("Enhanced image saved:", output_path)


# ==========================================
# 7. PROGRAM OPTIONS
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["train", "enhance"]
    )

    parser.add_argument(
        "--data-dir",
        default="JWST_Mosaics"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--model",
        default="jwst_unet.pth"
    )

    parser.add_argument("--input")

    parser.add_argument(
        "--output",
        default="enhanced.fits"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    if args.mode == "train":

        train(
            args.data_dir,
            args.epochs,
            args.batch_size,
            args.model,
            args.resume
        )

    elif args.mode == "enhance":

        if not args.input:
            parser.error(
                "--input is required for enhancement."
            )

        enhance(
            args.model,
            args.input,
            args.output
        )


if __name__ == "__main__":
    main()
