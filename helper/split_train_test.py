import os
import shutil
from pathlib import Path
import random

# Configuration
INPUT_DIR = "datasets_test/video_processed_21_12_test"                    # Root directory with class folders
OUTPUT_TRAIN_DIR = "datasets_test/video_processed_21_12_test_small"   # Output training dataset
OUTPUT_TEST_DIR = "datasets_test/video_processed_21_12_test_delete"     # Output test dataset
TRAIN_RATIO = 0.8                  # how much data to use for training (rest for testing)
BALANCE_CLASSES = True                # If True, equalize number of images per class (samples down to min class size)
RANDOM_SEED = 42                       # Set to None for non-deterministic shuffling
ALLOWED_EXTS = {".png", ".jpg", ".jpeg"}  # Supported image extensions (case-insensitive)
CLEAR_OUTPUT = True                    # If True, clears output folders before copying (prevents accumulating duplicates across runs)

if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)

def split_dataset(input_dir, output_train_dir, output_test_dir, train_ratio, balance_classes=False, clear_output=CLEAR_OUTPUT):
    """
    Split dataset into train/test from class folders.

        Supported input structures under input_dir:
        - Flat class folders containing images directly:
        input_dir/
            class1/ (contains images)
            class2/ (contains images)
        - Nested class folders with subfolders "1" and/or "2" containing images:
        input_dir/
            class1/1/ (images)
            class1/2/ (images)
            class2/1/ (images)
            class2/2/ (images)
    - Fallback: any PNGs found recursively under each class folder

    Output:
    output_train_dir/
        class1/ (train_ratio of images)
        class2/
        ...
    output_test_dir/
        class1/ (1 - train_ratio of images)
        class2/
        ...
    """
    input_path = Path(input_dir)
    train_path = Path(output_train_dir)
    test_path = Path(output_test_dir)
    
    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    # Prepare output directories
    if CLEAR_OUTPUT:
        if train_path.exists():
            shutil.rmtree(train_path)
        if test_path.exists():
            shutil.rmtree(test_path)
    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)
    
    # Find all class directories (any immediate subdirectory under input)
    class_dirs = [d for d in input_path.iterdir() if d.is_dir()]
    
    if not class_dirs:
        print(f"No class directories found in {input_dir}")
        return
    
    print(f"Found {len(class_dirs)} class directories")
    print(f"Train ratio: {train_ratio * 100:.0f}%")
    print(f"Test ratio: {(1 - train_ratio) * 100:.0f}%")
    print(f"Balance classes: {balance_classes}\n")
    
    def collect_pngs_from_class_dir(cdir: Path):
        """Collect image files for a class directory supporting multiple layouts.

        Note: On Windows, filesystem/glob can be case-insensitive; avoid combining
        patterns like *.png + *.PNG which can yield duplicates. Instead, filter
        by suffix.lower() against ALLOWED_EXTS.
        """
        imgs = []

        # Case 1: images directly inside the class folder
        imgs.extend([p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS])

        # Case 2: any number of immediate subfolders (not just 1/2)
        for sdir in cdir.iterdir():
            if sdir.is_dir():
                imgs.extend([p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS])

        if imgs:
            return imgs, "direct-or-subfolders"

        # Case 3: Fallback recursive search under the class folder
        recursive_imgs = [p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXTS]
        if recursive_imgs:
            return recursive_imgs, "recursive"

        return [], "none"

    # First pass: collect all images per class
    class_images = {}
    class_modes = {}
    for class_dir in sorted(class_dirs):
        imgs, mode = collect_pngs_from_class_dir(class_dir)
        if imgs:
            # Deduplicate by normalized path (case-insensitive on Windows, case-sensitive on Unix)
            # Use .resolve().as_posix().lower() to ensure consistent keys across platforms
            seen = {}
            for p in imgs:
                key = p.resolve().as_posix().lower()
                if key not in seen:
                    seen[key] = p
            unique = list(seen.values())
            class_images[class_dir.name] = unique
            class_modes[class_dir.name] = mode
    
    # Determine target size per class if balancing
    min_class_size = None
    if balance_classes and class_images:
        min_class_size = min(len(imgs) for imgs in class_images.values())
        print(f"Balancing enabled: Limiting each class to {min_class_size} images (smallest class size)\n")
    
    total_train = 0
    total_test = 0
    
    for class_dir in sorted(class_dirs):
        class_name = class_dir.name
        print(f"Processing class: {class_name}")
        
        # Get images from first pass
        if class_name not in class_images:
            print(f"  WARNING: No image files found for class {class_name}")
            continue
        
        all_images = class_images[class_name]
        mode = class_modes.get(class_name, "none")
        if mode == "direct-or-subfolders":
            print("  Layout detected: images in class folder and/or subfolders")
        elif mode == "recursive":
            print("  Layout detected: recursive search under class folder")
        else:
            print("  Layout detected: unknown (no images)")
        
        # Shuffle and apply balancing if enabled
        random.shuffle(all_images)
        if balance_classes and min_class_size is not None:
            all_images = all_images[:min_class_size]
            print(f"  Original: {len(class_images[class_name])}, Balanced to: {len(all_images)}")
        else:
            print(f"  Total images: {len(all_images)}")
        
        # Split into train/test
        split_idx = int(len(all_images) * train_ratio)
        train_images = all_images[:split_idx]
        test_images = all_images[split_idx:]
        
        print(f"  Train: {len(train_images)}, Test: {len(test_images)}")
        
        # Create class directories in output
        train_class_dir = train_path / class_name
        test_class_dir = test_path / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        test_class_dir.mkdir(parents=True, exist_ok=True)
        
        def copy_unique(src: Path, target_dir: Path):
            """Copy image ensuring no overwrite by adjusting name if needed."""
            base = src.stem
            ext = src.suffix
            dest = target_dir / (base + ext)
            idx = 1
            while dest.exists():
                dest = target_dir / (f"{base}_{idx}{ext}")
                idx += 1
            shutil.copy2(src, dest)

        # Copy training images
        for img_path in train_images:
            copy_unique(img_path, train_class_dir)

        # Copy test images
        for img_path in test_images:
            copy_unique(img_path, test_class_dir)
        
        total_train += len(train_images)
        total_test += len(test_images)
        print()
    
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total training images:   {total_train}")
    print(f"Total test images:       {total_test}")
    print(f"Total images:            {total_train + total_test}")
    print(f"\nOutput directories:")
    print(f"  Training: {output_train_dir}")
    print(f"  Test:     {output_test_dir}")

if __name__ == "__main__":
    print("=" * 80)
    print("TRAIN/TEST DATASET SPLIT TOOL")
    print("=" * 80)
    print(f"Input:       {INPUT_DIR}")
    print(f"Train out:   {OUTPUT_TRAIN_DIR}")
    print(f"Test out:    {OUTPUT_TEST_DIR}")
    print(f"Split ratio: {TRAIN_RATIO * 100:.0f}% train, {(1 - TRAIN_RATIO) * 100:.0f}% test")
    print(f"Balance:     {BALANCE_CLASSES}\n")
    print(f"Clear output:    {CLEAR_OUTPUT}\n")
    
    split_dataset(INPUT_DIR, OUTPUT_TRAIN_DIR, OUTPUT_TEST_DIR, TRAIN_RATIO, BALANCE_CLASSES, CLEAR_OUTPUT)
