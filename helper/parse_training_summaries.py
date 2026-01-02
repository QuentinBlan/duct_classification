"""
Helper script to parse training summary files and create/append to a CSV report.

Modify the SUMMARIES_FOLDER constant to point to your training summaries directory.
"""

import os
import re
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional


# ============================================================================
# CONFIGURATION - MODIFY THIS
# ============================================================================
SUMMARIES_FOLDER = r"trained_models"
EXPERIMENT_LABEL = "31"
CSV_FILE = "trained_models/training_results.csv"  # Path to existing CSV to append to (leave empty to create new)
# ============================================================================


def parse_training_summary(file_path: str) -> Optional[Dict[str, Any]]:

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        data = {}
        
        # Extract training metadata
        match = re.search(r'Training Date: (.*?)$', content, re.MULTILINE)
        data['training_date'] = match.group(1).strip() if match else "N/A"
        
        match = re.search(r'Model File: (.*?)$', content, re.MULTILINE)
        data['model_file'] = match.group(1).strip() if match else "N/A"
        
        # Dataset configuration
        match = re.search(r'Training Dataset: (.*?)$', content, re.MULTILINE)
        data['training_dataset'] = match.group(1).strip() if match else "N/A"
        
        match = re.search(r'Validation Dataset: (.*?)$', content, re.MULTILINE)
        data['validation_dataset'] = match.group(1).strip() if match else "N/A"
        
        match = re.search(r'Augmentation Used: (.*?)$', content, re.MULTILINE)
        data['augmentation_used'] = match.group(1).strip() if match else "N/A"
        
        match = re.search(r'Number of Classes: (\d+)', content)
        data['num_classes'] = int(match.group(1)) if match else 0
        
        match = re.search(r'Classes: (.*?)$', content, re.MULTILINE)
        data['classes'] = match.group(1).strip() if match else "N/A"
        
        match = re.search(r'Training Samples: (\d+)', content)
        data['training_samples'] = int(match.group(1)) if match else 0
        
        match = re.search(r'Validation Samples: (\d+)', content)
        data['validation_samples'] = int(match.group(1)) if match else 0
        
        # Model architecture
        match = re.search(r'Base Model: (.*?)$', content, re.MULTILINE)
        data['base_model'] = match.group(1).strip() if match else "N/A"
        
        # Validation metrics (macro)
        match = re.search(r'Accuracy: ([\d.]+)%', content)
        data['accuracy'] = float(match.group(1)) if match else 0.0
        
        match = re.search(r'Macro Precision: ([\d.]+)%', content)
        data['macro_precision'] = float(match.group(1)) if match else 0.0
        
        match = re.search(r'Macro Recall: ([\d.]+)%', content)
        data['macro_recall'] = float(match.group(1)) if match else 0.0
        
        match = re.search(r'Macro F1: ([\d.]+)%', content)
        data['macro_f1'] = float(match.group(1)) if match else 0.0
        
        # Per-class metrics
        per_class_metrics = extract_per_class_metrics(content)
        data['per_class_metrics'] = per_class_metrics
        
        # Add timestamp of when this record was created
        data['record_timestamp'] = datetime.now().isoformat()
        data['experiment_label'] = EXPERIMENT_LABEL
        
        return data
    
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None


def extract_per_class_metrics(content: str) -> Dict[str, Dict[str, float]]:

    per_class = {}
    
    match = re.search(
        r'PER-CLASS METRICS.*?(?=={10,}|$)',
        content,
        re.DOTALL
    )
    
    if not match:
        return per_class
    
    metrics_section = match.group(0)
    lines = metrics_section.split('\n')
    
    # Skip header lines until we find the data
    in_data = False
    for line in lines:
        line = line.strip()
        
        if not line or line.startswith('Class Name'):
            in_data = True
            continue
        
        if in_data and line.startswith('-'):
            continue
        
        if in_data and line:
            # Parse data line
            parts = line.split()
            if len(parts) >= 5:
                try:
                    class_name = parts[0].lower()  # Normalize to lowercase
                    precision = float(parts[1])
                    recall = float(parts[2])
                    f1 = float(parts[3])
                    support = int(parts[4])
                    
                    per_class[class_name] = {
                        'precision': precision,
                        'recall': recall,
                        'f1': f1,
                        'support': support
                    }
                except (ValueError, IndexError):
                    continue
    
    return per_class


def get_all_class_names(all_data: List[Dict]) -> List[str]:
    """Get all unique class names across all records."""
    classes = set()
    for record in all_data:
        if 'per_class_metrics' in record:
            classes.update(record['per_class_metrics'].keys())
    return sorted(list(classes))


def create_csv_headers(all_class_names: List[str]) -> List[str]:
    """Create CSV headers including per-class metrics columns."""
    headers = [
        'record_timestamp',
        'experiment_label',
        'model_file',
        'training_date',
        'base_model',
        'augmentation_used',
        'num_classes',
        'classes',
        'training_dataset',
        'validation_dataset',
        'training_samples',
        'validation_samples',
        'accuracy',
        'macro_precision',
        'macro_recall',
        'macro_f1',
    ]
    
    # Add per-class metrics columns
    for class_name in all_class_names:
        headers.extend([
            f'{class_name}_precision',
            f'{class_name}_recall',
            f'{class_name}_f1',
            f'{class_name}_support',
        ])
    
    return headers


def data_to_csv_row(data: Dict[str, Any], all_class_names: List[str]) -> Dict[str, Any]:
    """Convert parsed data to a CSV row."""
    row = {
        'record_timestamp': data.get('record_timestamp', ''),
        'experiment_label': data.get('experiment_label', ''),
        'model_file': data.get('model_file', ''),
        'training_date': data.get('training_date', ''),
        'base_model': data.get('base_model', ''),
        'augmentation_used': data.get('augmentation_used', ''),
        'num_classes': data.get('num_classes', ''),
        'classes': data.get('classes', ''),
        'training_dataset': data.get('training_dataset', ''),
        'validation_dataset': data.get('validation_dataset', ''),
        'training_samples': data.get('training_samples', ''),
        'validation_samples': data.get('validation_samples', ''),
        'accuracy': data.get('accuracy', ''),
        'macro_precision': data.get('macro_precision', ''),
        'macro_recall': data.get('macro_recall', ''),
        'macro_f1': data.get('macro_f1', ''),
    }
    
    # Add per-class metrics
    per_class = data.get('per_class_metrics', {})
    for class_name in all_class_names:
        if class_name in per_class:
            metrics = per_class[class_name]
            row[f'{class_name}_precision'] = metrics.get('precision', '')
            row[f'{class_name}_recall'] = metrics.get('recall', '')
            row[f'{class_name}_f1'] = metrics.get('f1', '')
            row[f'{class_name}_support'] = metrics.get('support', '')
        else:
            row[f'{class_name}_precision'] = ''
            row[f'{class_name}_recall'] = ''
            row[f'{class_name}_f1'] = ''
            row[f'{class_name}_support'] = ''
    
    return row


def find_next_csv_filename(folder: str, base_name: str = 'training_results') -> str:
    """Find next available CSV filename (training_results.csv, training_results_1.csv, etc.)"""
    csv_path = Path(folder) / f'{base_name}.csv'
    
    if not csv_path.exists():
        return str(csv_path)
    
    counter = 1
    while True:
        csv_path = Path(folder) / f'{base_name}_{counter}.csv'
        if not csv_path.exists():
            return str(csv_path)
        counter += 1


def main():
    """Main execution function."""
    
    # Verify folder exists
    if not os.path.isdir(SUMMARIES_FOLDER):
        print(f"Error: Folder does not exist: {SUMMARIES_FOLDER}")
        return
    
    # Find all txt files
    txt_files = list(Path(SUMMARIES_FOLDER).glob('*_training_summary.txt'))
    
    if not txt_files:
        print(f"No training summary files found in {SUMMARIES_FOLDER}")
        return
    
    print(f"Found {len(txt_files)} training summary file(s)")
    
    # Parse all files
    all_data = []
    for txt_file in sorted(txt_files):
        print(f"Parsing: {txt_file.name}")
        parsed = parse_training_summary(str(txt_file))
        if parsed:
            all_data.append(parsed)
        else:
            print(f"  ⚠ Failed to parse: {txt_file.name}")
    
    if not all_data:
        print("No data was successfully parsed.")
        return
    
    # Get all unique class names
    all_class_names = get_all_class_names(all_data)
    print(f"Found classes: {all_class_names}")
    
    # Determine CSV path and mode
    if CSV_FILE and os.path.exists(CSV_FILE):
        csv_path = CSV_FILE
        mode = 'append'
        print(f"Appending to existing CSV: {csv_path}")
    else:
        if CSV_FILE:
            csv_path = CSV_FILE
            mode = 'create'
            print(f"Creating new CSV (file didn't exist): {csv_path}")
        else:
            csv_path = find_next_csv_filename(SUMMARIES_FOLDER)
            mode = 'create'
            print(f"Creating new CSV: {csv_path}")
    
    headers = create_csv_headers(all_class_names)
    
    try:
        if mode == 'append':
            # Append mode: add rows without header
            with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=headers)
                
                for data in all_data:
                    row = data_to_csv_row(data, all_class_names)
                    writer.writerow(row)
            
            print(f"✓ Successfully appended {len(all_data)} record(s)")
        else:
            # Create mode: write header and rows
            with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=headers)
                writer.writeheader()
                
                for data in all_data:
                    row = data_to_csv_row(data, all_class_names)
                    writer.writerow(row)
            
            print(f"✓ Successfully created CSV with {len(all_data)} record(s)")
    
    except Exception as e:
        print(f"Error writing CSV: {e}")


if __name__ == '__main__':
    main()
