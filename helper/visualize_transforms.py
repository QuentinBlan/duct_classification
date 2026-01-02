"""
Visualize image transforms to understand preprocessing pipeline.
Shows original vs. transformed images side by side.
"""

import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import os

# =====================
# Configuration
# =====================
# Edit these to match your train.py setup
DATASET_PATH = "datasets_train/doom_or_ac_train"  # Root dataset folder with class subfolders
RESIZE_RESOLUTION = (224, 224)
MEAN_STD = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet normalization

# Define transforms (same as in train.py)
transform_val = transforms.Compose([
    transforms.Resize(RESIZE_RESOLUTION),
    transforms.ToTensor(),
    transforms.Normalize(*MEAN_STD),
])

def denormalize(tensor, mean, std):
    """Denormalize a tensor for visualization."""
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    return tensor * std + mean

def visualize_transforms():
    """Find first image in dataset and show original vs. transformed."""
    dataset_path = Path(DATASET_PATH)
    
    if not dataset_path.exists():
        print(f"ERROR: Dataset path not found: {DATASET_PATH}")
        return
    
    # Find first image
    image_path = None
    for class_dir in dataset_path.iterdir():
        if class_dir.is_dir():
            for img_file in class_dir.iterdir():
                if img_file.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
                    image_path = img_file
                    break
            if image_path:
                break
    
    if not image_path:
        print(f"ERROR: No images found in {DATASET_PATH}")
        return
    
    print(f"Loaded image: {image_path}")
    
    # Load original image
    orig_img = Image.open(image_path).convert('RGB')
    
    # Apply transforms
    transformed_img = transform_val(orig_img)
    
    # Denormalize for visualization
    denorm_img = denormalize(transformed_img, MEAN_STD[0], MEAN_STD[1])
    denorm_img = torch.clamp(denorm_img, 0, 1)  # Clamp to [0, 1]
    denorm_img = denorm_img.permute(1, 2, 0).numpy()  # CHW -> HWC
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original
    axes[0].imshow(orig_img)
    axes[0].set_title(f"Original\n{orig_img.size}")
    axes[0].axis('off')
    
    # Transformed
    axes[1].imshow(denorm_img)
    axes[1].set_title(f"After Transform\n{RESIZE_RESOLUTION}")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('transform_preview.png', dpi=150, bbox_inches='tight')
    print(f"Preview saved to: transform_preview.png")
    plt.show()

if __name__ == "__main__":
    print("=" * 80)
    print("IMAGE TRANSFORM VISUALIZER")
    print("=" * 80)
    print(f"Dataset: {DATASET_PATH}")
    print(f"Resize to: {RESIZE_RESOLUTION}")
    print(f"Normalization: ImageNet (mean={MEAN_STD[0]}, std={MEAN_STD[1]})")
    print()
    
    visualize_transforms()
