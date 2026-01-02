from PIL import Image
import os
from pathlib import Path

# Configuration
INPUT_DATASET = "datasets/dataset_big_07_12_001/"
OUTPUT_DATASET = "datasets/dataset_big_07_12_001_cropped/"

# Original and target dimensions
ORIGINAL_SIZE = (640, 480)
TARGET_SIZE = (320, 240)

def crop_center(img, target_width, target_height):
    """Crop the center of an image to target dimensions."""
    width, height = img.size
    
    # Calculate crop box (left, upper, right, lower)
    left = (width - target_width) // 2
    top = (height - target_height) // 2
    right = left + target_width
    bottom = top + target_height
    
    return img.crop((left, top, right, bottom))

def crop_dataset(input_dir, output_dir, target_size):
    """
    Crop all images in a dataset while preserving directory structure.
    
    Args:
        input_dir: Root directory of input dataset
        output_dir: Root directory for output dataset
        target_size: Tuple of (width, height) for cropped images
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(input_path.rglob(f'*{ext}'))
        image_files.extend(input_path.rglob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    total_images = len(image_files)
    print(f"Found {total_images} images to crop")
    print(f"Target size: {target_size[0]}x{target_size[1]}\n")
    
    processed = 0
    skipped = 0
    
    for img_path in image_files:
        try:
            # Calculate relative path from input root
            rel_path = img_path.relative_to(input_path)
            output_file = output_path / rel_path
            
            # Create output subdirectory if needed
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Open, crop, and save image
            with Image.open(img_path) as img:
                # Convert to RGB if needed (handles RGBA, grayscale, etc.)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Crop center
                cropped_img = crop_center(img, target_size[0], target_size[1])
                
                # Save with same format
                cropped_img.save(output_file, quality=95)
            
            processed += 1
            
            # Progress indicator
            progress = (processed / total_images) * 100
            print(f"\rProgress: {processed}/{total_images} ({progress:.1f}%) - {rel_path}", end="")
            
        except Exception as e:
            print(f"\nError processing {img_path}: {e}")
            skipped += 1
    
    print(f"\n\nCropping complete!")
    print(f"Processed: {processed} images")
    print(f"Skipped: {skipped} images")
    print(f"Output saved to: {output_dir}")

if __name__ == "__main__":
    print("=" * 80)
    print("DATASET CROPPING TOOL")
    print("=" * 80)
    print(f"Input:  {INPUT_DATASET}")
    print(f"Output: {OUTPUT_DATASET}")
    print(f"Crop:   {ORIGINAL_SIZE[0]}x{ORIGINAL_SIZE[1]} → {TARGET_SIZE[0]}x{TARGET_SIZE[1]} (center)\n")
    
    crop_dataset(INPUT_DATASET, OUTPUT_DATASET, TARGET_SIZE)
