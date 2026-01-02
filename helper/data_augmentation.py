from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
import os
from PIL import Image
from datetime import datetime

dataset_folder = "Session_20251225_002043"

input_dir = "datasets/" + dataset_folder
output_dir = "datasets_augmented/" + dataset_folder

os.makedirs(output_dir, exist_ok=True)

# Augmentation parameters
AUGMENTATIONS_PER_IMAGE = 5
RESIZE_RESOLUTION = (224, 224)
ROTATION_DEGREES = 5
BRIGHTNESS = 0.3
CONTRAST = 0.3
SATURATION = 0.2
PERSPECTIVE_DISTORTION = 0.3
BLUR_KERNEL_SIZE = 3
BLUR_SIGMA = (0.1, 2.0)

mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Image transformations with minimal augmentation
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(RESIZE_RESOLUTION, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomRotation(ROTATION_DEGREES),
    transforms.ColorJitter(brightness=BRIGHTNESS, contrast=CONTRAST, saturation=SATURATION),
    transforms.RandomPerspective(distortion_scale=PERSPECTIVE_DISTORTION),
    transforms.GaussianBlur(kernel_size=BLUR_KERNEL_SIZE, sigma=BLUR_SIGMA),
    transforms.ToTensor(),
    #transforms.Normalize(*mean_std),
])

transform_train = transforms.Compose([
    transforms.Resize(RESIZE_RESOLUTION),
    transforms.ToTensor(),
    #transforms.Normalize(*mean_std),
])

train_dataset = datasets.ImageFolder(input_dir, transform=transform_train)

# Create class subdirectories in output folder
for class_name in train_dataset.classes:
    os.makedirs(os.path.join(output_dir, class_name), exist_ok=True)

# Track statistics
class_image_counts = {class_name: 0 for class_name in train_dataset.classes}
original_class_counts = {class_name: 0 for class_name in train_dataset.classes}

total_images = len(train_dataset)
total_operations = total_images * AUGMENTATIONS_PER_IMAGE

print(f"Starting augmentation of {total_images} images...")
print(f"Generating {AUGMENTATIONS_PER_IMAGE} augmented versions per image")
print(f"Total augmented images to generate: {total_operations}\n")

for idx in range(len(train_dataset)):
    # Get class name from label
    _, label = train_dataset[idx]
    class_name = train_dataset.classes[label]
    original_class_counts[class_name] += 1
    
    for i in range(AUGMENTATIONS_PER_IMAGE):  # Generate augmented versions of each image
        # Convert the tensor back to a PIL image
        image, label = train_dataset[idx]
        image_pil: Image.Image = transforms.ToPILImage()(image)
        
        # Get class name from label
        class_name = train_dataset.classes[label]
        
        # Get original filename
        original_path = train_dataset.imgs[idx][0]
        original_filename = os.path.splitext(os.path.basename(original_path))[0]

        # Create a filename for the augmented image
        output_path = os.path.join(output_dir, class_name, f"{original_filename}_aug_{i}.jpg")

        # Save the image
        image_pil.save(output_path)
        class_image_counts[class_name] += 1
    
    # Progress meter
    progress = ((idx + 1) / total_images) * 100
    completed_operations = (idx + 1) * AUGMENTATIONS_PER_IMAGE
    print(f"\rProgress: [{idx + 1}/{total_images}] {progress:.1f}% | Augmented images: {completed_operations}/{total_operations}", end="")

print("\n\nAugmentation complete!")

# Create detailed summary file
summary_path = os.path.join(output_dir, "augmentation_summary.txt")
with open(summary_path, "w") as f:
    f.write("=" * 80 + "\n")
    f.write("DATA AUGMENTATION SUMMARY\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"Generation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Input Directory: {input_dir}\n")
    f.write(f"Output Directory: {output_dir}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("AUGMENTATION SETTINGS\n")
    f.write("-" * 80 + "\n")
    f.write(f"Augmentations per image: {AUGMENTATIONS_PER_IMAGE}\n")
    f.write(f"Image resize resolution: {RESIZE_RESOLUTION}\n")
    f.write(f"Random rotation: +/-{ROTATION_DEGREES} degrees\n")
    f.write(f"Color jitter:\n")
    f.write(f"  - Brightness: {BRIGHTNESS}\n")
    f.write(f"  - Contrast: {CONTRAST}\n")
    f.write(f"  - Saturation: {SATURATION}\n")
    f.write(f"Perspective distortion scale: {PERSPECTIVE_DISTORTION}\n")
    f.write(f"Gaussian blur:\n")
    f.write(f"  - Kernel size: {BLUR_KERNEL_SIZE}\n")
    f.write(f"  - Sigma range: {BLUR_SIGMA}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("IMAGE COUNTS PER CLASS\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Class Name':<40} {'Original':<12} {'Augmented':<12}\n")
    f.write("-" * 80 + "\n")
    
    total_original = 0
    total_augmented = 0
    for class_name in sorted(train_dataset.classes):
        orig_count = original_class_counts[class_name]
        aug_count = class_image_counts[class_name]
        total_original += orig_count
        total_augmented += aug_count
        f.write(f"{class_name:<40} {orig_count:<12} {aug_count:<12}\n")
    
    f.write("-" * 80 + "\n")
    f.write(f"{'TOTAL':<40} {total_original:<12} {total_augmented:<12}\n")
    f.write("-" * 80 + "\n\n")
    
    f.write(f"Total number of classes: {len(train_dataset.classes)}\n")
    f.write(f"Total original images: {total_original}\n")
    f.write(f"Total augmented images generated: {total_augmented}\n")

print(f"\nAugmented images saved to {output_dir}")
print(f"Summary saved to {summary_path}")


