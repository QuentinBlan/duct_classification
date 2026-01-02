import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import random

# Configuration
INPUT_DATASET = "datasets\Session_20251227_161739"
OUTPUT_DATASET = "datasets_train/final_2/no_shader_noise"
BRIGHTNESS_FACTOR = 1  # 1 -- no change
NOISE_STD = 0.02          # Gaussian noise std (0-1 range). Try 0.02 - 0.08.
RANDOM_SEED = 42
MODIF_REAL_FRAME = False  # If False, images with 'frame' in name are copied unchanged

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}

if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)

def add_gaussian_noise(img: Image.Image, noise_std: float) -> Image.Image:
    # Convert to numpy array in [0, 1]
    arr = np.asarray(img).astype(np.float32) / 255.0
    noise = np.random.normal(loc=0.0, scale=noise_std, size=arr.shape).astype(np.float32)
    arr_noisy = np.clip(arr + noise, 0.0, 1.0)
    arr_uint8 = (arr_noisy * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr_uint8)

def process_dataset(input_dir: str, output_dir: str, brightness_factor: float, noise_std: float, modif_real_frame: bool):
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    output_path.mkdir(parents=True, exist_ok=True)

    # Gather files (case-insensitive, deduplicated)
    image_files = []
    for p in input_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(p)
    # Deduplicate by resolved path to avoid double counting on case-insensitive FS
    image_files = list({str(p.resolve()): p for p in image_files}.values())

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    total = len(image_files)
    processed = 0
    skipped = 0

    print(f"Found {total} images")
    print(f"Brightness factor: {brightness_factor}")
    print(f"Noise std: {noise_std}\n")

    for img_path in image_files:
        try:
            rel_path = img_path.relative_to(input_path)
            out_file = output_path / rel_path
            out_file.parent.mkdir(parents=True, exist_ok=True)

            # Check if image has 'frame' in name and should be copied unchanged
            if not modif_real_frame and 'frame' in img_path.name.lower():
                # Copy unchanged
                with Image.open(img_path) as img:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.save(out_file, quality=95)
            else:
                # Apply brightness and noise modifications
                with Image.open(img_path) as img:
                    if img.mode != "RGB":
                        img = img.convert("RGB")

                    # Apply brightness then noise
                    img_bright = adjust_brightness(img, brightness_factor)
                    img_noisy = add_gaussian_noise(img_bright, noise_std)

                    img_noisy.save(out_file, quality=95)

            processed += 1
            progress = (processed / total) * 100
            print(f"\rProgress: {processed}/{total} ({progress:.1f}%) - {rel_path}", end="")

        except Exception as e:
            print(f"\nError processing {img_path}: {e}")
            skipped += 1

    print("\n\nDone.")
    print(f"Processed: {processed}")
    print(f"Skipped:   {skipped}")
    print(f"Output:    {output_dir}")

if __name__ == "__main__":
    print("=" * 80)
    print("BRIGHTNESS + NOISE AUGMENTATION")
    print("=" * 80)
    print(f"Input:       {INPUT_DATASET}")
    print(f"Output:      {OUTPUT_DATASET}")
    print(f"Brightness:  {BRIGHTNESS_FACTOR}")
    print(f"Noise std:   {NOISE_STD}")
    print(f"Modify real frames: {MODIF_REAL_FRAME}\n")

    process_dataset(INPUT_DATASET, OUTPUT_DATASET, BRIGHTNESS_FACTOR, NOISE_STD, MODIF_REAL_FRAME)
