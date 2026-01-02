import torch
import torchvision.models as models
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F
import os
from pathlib import Path
from datetime import datetime
from helper.metrics import evaluate_model, format_confusion_matrix, save_confusion_matrix_plot

# =====================
# Configuration (edit these)
# =====================
MODEL_PATH = "trained_models/best/pipe_classifier_20251231_021406.pth"  # Change to your model
DATASET_PATH = "datasets_test/cable/output"  # Dataset to test on
MODEL_TYPE = "convnext"  # options: "convnext", "shufflenet", "efficientnet"
BATCH_SIZE = 32
RESIZE_RESOLUTION = (224, 224)


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

def create_model(model_type, num_classes, device):
    """Create model architecture based on type."""
    if model_type == "convnext":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif model_type == "shufflenet":
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_type == "efficientnet":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.to(device)
    model.eval()
    return model

def load_model(model_path, model_type, device):
    """Load a trained model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Load dataset to get number of classes and class names
    dataset = datasets.ImageFolder(DATASET_PATH)
    num_classes = len(dataset.classes)
    class_names = dataset.classes
    
    # Create and load model
    model = create_model(model_type, num_classes, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    return model, class_names

def test_dataset(model_path, dataset_path, model_type, device):
    """Test model on entire dataset."""
    print(f"Loading model: {model_path}")
    model, class_names = load_model(model_path, model_type, device)
    print(f"Model loaded successfully\n")
    
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {list(class_names)}\n")
    
    # Create dataset and loader
    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize(RESIZE_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(*mean_std),
    ])
    
    dataset = datasets.ImageFolder(dataset_path, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Dataset: {dataset_path}")
    print(f"Total samples: {len(dataset)}\n")
    
    print("=" * 90)
    print("Testing on dataset...")
    print("=" * 90)

    metrics = evaluate_model(model, loader, class_names, device, show_progress=True)

    overall = metrics["overall"]
    per_class = metrics["per_class"]
    conf = metrics["confusion_matrix"]

    print("\n" + "=" * 90)
    print("OVERALL RESULTS")
    print("=" * 90)
    print(f"Overall Accuracy: {overall['accuracy']:.2f}% ({overall['correct']}/{overall['total']})")
    print(f"Macro Precision: {overall['macro_precision']:.2f}%")
    print(f"Macro Recall:    {overall['macro_recall']:.2f}%")
    print(f"Macro F1:        {overall['macro_f1']:.2f}%\n")
    
    print("=" * 90)
    print("PER-CLASS RESULTS")
    print("=" * 90)
    print(f"{'Class Name':<40} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<8}")
    print("-" * 90)
    for c in per_class:
        print(f"{c['name']:<40} {c['precision']:<12.2f} {c['recall']:<12.2f} {c['f1']:<12.2f} {c['support']:<8}")
    print("-" * 90)
    print(f"{'TOTAL':<40} {overall['macro_precision']:<12.2f} {overall['macro_recall']:<12.2f} {overall['macro_f1']:<12.2f} {overall['total']:<8}\n")

    print("=" * 90)
    print("CONFUSION MATRIX (rows=actual, cols=predicted)")
    print("=" * 90)
    print(format_confusion_matrix(conf, class_names) + "\n")

    # Return metrics for logging
    return {
        'overall': overall,
        'per_class': per_class,
        'class_names': class_names,
        'confusion_matrix': conf,
        'num_classes': num_classes
    }

def test_single_image(model_path, image_path, model_type, device):
    """Test model on a single image."""
    print(f"Loading model: {model_path}")
    model, class_names = load_model(model_path, model_type, device)
    print(f"Model loaded successfully\n")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load and transform image
    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize(RESIZE_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(*mean_std),
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = probabilities.max(1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item() * 100
    
    print(f"Image: {image_path}")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence_score:.2f}%\n")
    
    print("Class Probabilities:")
    for i, class_name in enumerate(class_names):
        prob = probabilities[0][i].item() * 100
        print(f"  {class_name:<40} {prob:>6.2f}%")
    
    # Display image with prediction
    plt.imshow(img)
    plt.title(f"Predicted: {predicted_class} ({confidence_score:.1f}%)")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    import sys
    
    print("=" * 90)
    print("MODEL TESTING SCRIPT")
    print("=" * 90)
    print(f"Model Path: {MODEL_PATH}")
    print(f"Model Type: {MODEL_TYPE}\n")
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("\nAvailable models:")
        models_dir = Path("trained_models")
        if models_dir.exists():
            for model_file in sorted(models_dir.glob("*.pth")):
                print(f"  - {model_file.name}")
        sys.exit(1)
    
    # Test full dataset
    print("Testing on full dataset...")
    results = test_dataset(MODEL_PATH, DATASET_PATH, MODEL_TYPE, device)
    
    # Save test log
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = Path(MODEL_PATH).stem
    log_filename = f"test_log_{model_filename}_{timestamp}.txt"
    log_dir = Path("test_logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / log_filename
    
    with open(log_path, 'w') as f:
        f.write("=" * 90 + "\n")
        f.write("MODEL TEST RESULTS\n")
        f.write("=" * 90 + "\n\n")
        
        f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model File: {MODEL_PATH}\n")
        f.write(f"Model Type: {MODEL_TYPE}\n")
        f.write(f"Device: {device}\n\n")
        
        f.write("-" * 90 + "\n")
        f.write("DATASET CONFIGURATION\n")
        f.write("-" * 90 + "\n")
        f.write(f"Test Dataset: {DATASET_PATH}\n")
        f.write(f"Number of Classes: {results['num_classes']}\n")
        f.write(f"Classes: {', '.join(results['class_names'])}\n")
        f.write(f"Total Samples: {results['overall']['total']}\n")
        f.write(f"Batch Size: {BATCH_SIZE}\n")
        f.write(f"Resize Resolution: {RESIZE_RESOLUTION}\n\n")
        
        f.write("-" * 90 + "\n")
        f.write("OVERALL RESULTS\n")
        f.write("-" * 90 + "\n")
        f.write(f"Overall Accuracy: {results['overall']['accuracy']:.2f}%\n")
        f.write(f"Macro Precision: {results['overall']['macro_precision']:.2f}%\n")
        f.write(f"Macro Recall: {results['overall']['macro_recall']:.2f}%\n")
        f.write(f"Macro F1: {results['overall']['macro_f1']:.2f}%\n")
        f.write(f"Correct Predictions: {results['overall']['correct']} / {results['overall']['total']}\n\n")
        
        f.write("-" * 90 + "\n")
        f.write("PER-CLASS RESULTS\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Class Name':<40} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<8}\n")
        f.write("-" * 90 + "\n")
        for c in results['per_class']:
            f.write(f"{c['name']:<40} {c['precision']:<12.2f} {c['recall']:<12.2f} {c['f1']:<12.2f} {c['support']:<8}\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'TOTAL':<40} {results['overall']['macro_precision']:<12.2f} {results['overall']['macro_recall']:<12.2f} {results['overall']['macro_f1']:<12.2f} {results['overall']['total']:<8}\n")

        f.write("\n" + "-" * 90 + "\n")
        f.write("CONFUSION MATRIX (rows=actual, cols=predicted)\n")
        f.write("-" * 90 + "\n")
        f.write(format_confusion_matrix(results['confusion_matrix'], results['class_names']))

    # Save confusion matrix image next to the log
    cm_img_path = log_path.with_suffix('.png')
    save_confusion_matrix_plot(results['confusion_matrix'], results['class_names'], str(cm_img_path), title=f"Confusion Matrix — {model_filename}")
    print(f"Confusion matrix image saved to: {cm_img_path}")
    
    print(f"\nTest log saved to: {log_path}")


