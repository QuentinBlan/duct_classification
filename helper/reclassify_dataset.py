"""
Reclassify dataset by merging or renaming classes.

Example usage:
    python helper/reclassify_dataset.py --input datasets/original --output datasets/reclassified

"""

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import random


USUAL_CLASSES = [
    'straight',
    '45_left',
    '45_right',
    '90_left',
    '90_right',
    'T_left',
    'T_right',
    'T_side',
    'Y_back_left',
    'Y_back_left',
    'Y_front_left',
    'Y_front_left',
    'Y_side_left',
    'Y_side_right'
]

# Reclassification mapping: new_class -> [(old_class, percentage), ...]
# percentage is the fraction of samples from old_class to use (0.0-1.0)
RECLASSIFICATION_MAP: Dict[str, List[Tuple[str, float]]] = {
    'left': [('45_left', 0.5), ('90_left', 0.5)],
    'right': [('45_right', 0.5), ('90_right', 0.5)],
    'T_left': [('T_left', 0.33), ('Y_back_left', 0.33), ('Y_front_left', 0.33)],
    'T_right': [('T_right', 0.33), ('Y_back_right', 0.33), ('Y_front_right', 0.33)],
    'T_side': [('Y_side_right', 0.33), ('Y_side_left', 0.33), ('T_side', 0.33)],
}

""" RECLASSIFICATION_MAP: Dict[str, List[Tuple[str, float]]] = {
    'left': [('45_left', 0.5), ('90_left', 0.5)],
    'right': [('45_right', 0.5), ('90_right', 0.5)],
    'T_left': [('T_left', 1)],
    'T_right': [('T_right', 1)],
    'T_side': [('T_side', 1)],
} """


def get_images_from_class(input_dir: Path, class_name: str) -> List[Path]:
    """Get all image files from a class directory, de-duplicated across extensions."""
    class_dir = input_dir / class_name
    if not class_dir.exists():
        return []

    images: set[Path] = set()
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
        images.update(class_dir.glob(ext))
        images.update(class_dir.glob(ext.upper()))
    return list(images)


def reclassify_dataset(
    input_dir: str,
    output_dir: str,
    mapping: Dict[str, List[Tuple[str, float]]],
    seed: int = 42
):
    """
    Reclassify a dataset by merging classes according to the mapping.
    
    Args:
        input_dir: Source dataset directory (ImageFolder format)
        output_dir: Destination directory
        mapping: Dict of new_class -> [(old_class, percentage), ...]
        seed: Random seed for sampling
    """
    random.seed(seed)
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        raise ValueError(f"Input directory '{input_dir}' does not exist")
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    stats = {}
    
    for new_class, sources in mapping.items():
        new_class_dir = output_path / new_class
        if new_class_dir.exists():
            shutil.rmtree(new_class_dir)
        new_class_dir.mkdir(parents=True, exist_ok=True)

        total_copied = 0

        for old_class, percentage in sources:
            images = get_images_from_class(input_path, old_class)
            src_count = len(images)

            if not images:
                print(f"Warning: No images found for class '{old_class}'")
                continue

            # Sample the specified percentage (round for more balanced split)
            n_to_copy = min(round(src_count * percentage), src_count)
            selected = images if percentage == 1.0 else random.sample(images, n_to_copy)

            # Copy selected images
            for img_path in selected:
                # Create unique filename to avoid conflicts
                new_name = f"{old_class}_{img_path.name}"
                dest = new_class_dir / new_name
                shutil.copy2(img_path, dest)
                total_copied += 1

            print(f"  {old_class} ({src_count}) -> {new_class}: copied {len(selected)} images ({percentage*100:.0f}%)")

        stats[new_class] = total_copied
    
    print(f"\nReclassification complete!")
    print(f"Output directory: {output_path}")
    print("\nClass distribution:")
    for cls, count in sorted(stats.items()):
        print(f"  {cls}: {count} images")
    
    return stats


def show_available_classes(input_dir: str):
    """Display classes found in the input directory."""
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"Error: Directory '{input_dir}' does not exist")
        return
    
    classes = [d.name for d in input_path.iterdir() if d.is_dir()]
    
    print(f"\nClasses found in '{input_dir}':")
    for cls in sorted(classes):
        n_images = len(get_images_from_class(input_path, cls))
        print(f"  {cls}: {n_images} images")
    
    print(f"\nTotal: {len(classes)} classes")
    
    # Show which usual classes are missing
    missing = set(USUAL_CLASSES) - set(classes)
    if missing:
        print(f"\nMissing usual classes: {', '.join(sorted(missing))}")


def validate_mapping(mapping: Dict[str, List[Tuple[str, float]]]):
    """Validate the reclassification mapping."""
    errors = []
    
    for new_class, sources in mapping.items():
        if not sources:
            errors.append(f"Class '{new_class}' has no source mappings")
        
        for old_class, percentage in sources:
            if not 0.0 <= percentage <= 1.0:
                errors.append(f"Invalid percentage {percentage} for {old_class} -> {new_class} (must be 0.0-1.0)")
    
    if errors:
        print("Mapping validation errors:")
        for err in errors:
            print(f"  - {err}")
        return False
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Reclassify dataset by merging or renaming classes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show classes in a dataset
  python helper/reclassify_dataset.py --input datasets/original --show-classes
  
  # Reclassify with default mapping (edit RECLASSIFICATION_MAP in script)
  python helper/reclassify_dataset.py --input datasets/original --output datasets/merged
  
  # Use custom seed for sampling
  python helper/reclassify_dataset.py --input datasets/original --output datasets/merged --seed 123

Edit RECLASSIFICATION_MAP in the script to define your class merging rules.
        """
    )
    
    parser.add_argument('--input', type=str, required=True,
                        help='Input dataset directory (ImageFolder format)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for reclassified dataset')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sampling (default: 42)')
    parser.add_argument('--show-classes', action='store_true',
                        help='Show available classes in input directory and exit')
    
    args = parser.parse_args()
    
    if args.show_classes:
        show_available_classes(args.input)
    else:
        if not args.output:
            args.output = args.input.rstrip('/\\') + '_reclassified'
        
        if not RECLASSIFICATION_MAP:
            print("Warning: RECLASSIFICATION_MAP is empty. No reclassification will occur.")
            print("Edit the RECLASSIFICATION_MAP variable in this script to define your mapping.")
            print("\nExample mapping:")
            print("RECLASSIFICATION_MAP = {")
            print("    'left': [('45_left', 0.5), ('90_left', 0.5)],")
            print("    'right': [('45_right', 0.5), ('90_right', 0.5)],")
            print("}")
            exit(1)
        
        if validate_mapping(RECLASSIFICATION_MAP):
            reclassify_dataset(args.input, args.output, RECLASSIFICATION_MAP, args.seed)
