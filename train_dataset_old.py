from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from datetime import datetime
import os
from helper.metrics import evaluate_model, format_confusion_matrix, save_confusion_matrix_plot

# =====================
# Hyperparameters (edit)
# =====================
HP = {
    'model_type': 'shufflenet',  # options: 'convnext', 'shufflenet'
    'use_augmentation': False,  # options: True (use augmented dataset), False (use original)
    'batch_size': 32,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'scheduler_mode': 'max',
    'scheduler_factor': 0.5,
    'scheduler_patience': 3,
    'early_stop_patience': 10,
    'resize_resolution': (320, 240),
    'weights': 'DEFAULT',  # options: 'DEFAULT', 'IMAGENET1K_V1', or None
    'model_type': 'shufflenet',  # options: 'convnext', 'shufflenet', 'efficientnet'
}

# Dataset configuration
DATASET_FOLDER = "Session_20251225_002043_train_nostraight"
VALIDATION_DATASET = "datasets_test/real_21_12/real_test_21_12_curated_nostraight"

ORIGINAL_DATASET = "datasets_train/" + DATASET_FOLDER
AUGMENTED_DATASET = "datasets_augmented/" + DATASET_FOLDER

# Create unique model name with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
dataset_name = DATASET_FOLDER.rstrip("/")
model_name = f"pipe_classifier_{dataset_name}_{timestamp}.pth"
models_dir = "trained_models"
os.makedirs(models_dir, exist_ok=True)
model_path = os.path.join(models_dir, model_name)

if HP['weights'] in ('DEFAULT', 'IMAGENET1K_V1'):
    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
else:
    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

transform_val = transforms.Compose([
    transforms.Resize(HP['resize_resolution']),
    transforms.ToTensor(),
    transforms.Normalize(*mean_std),
])

# Load datasets
# Choose training dataset based on augmentation setting
if HP['use_augmentation']:
    train_dataset_path = AUGMENTED_DATASET
    print(f"Using AUGMENTED dataset for training: {AUGMENTED_DATASET}")
else:
    train_dataset_path = ORIGINAL_DATASET
    print(f"Using ORIGINAL dataset for training: {ORIGINAL_DATASET}")

train_dataset = datasets.ImageFolder(train_dataset_path, transform=transform_val)
val_dataset = datasets.ImageFolder(VALIDATION_DATASET, transform=transform_val)

# Use full augmented dataset for training, full original dataset for validation
train_loader = DataLoader(train_dataset, batch_size=HP['batch_size'], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=HP['batch_size'])

num_classes = len(train_dataset.classes)

# Model factory function
def create_model(model_type, weights_choice, num_classes):
    if model_type == 'convnext':
        # ConvNeXt Tiny
        weights_enum = None
        if weights_choice == 'DEFAULT':
            weights_enum = models.ConvNeXt_Tiny_Weights.DEFAULT
        elif weights_choice == 'IMAGENET1K_V1':
            weights_enum = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model = models.convnext_tiny(weights=weights_enum)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        model_name = "ConvNeXt-Tiny"
        
    elif model_type == 'shufflenet':
        # ShuffleNet V2 x1.0
        weights_enum = None
        if weights_choice == 'DEFAULT':
            weights_enum = models.ShuffleNet_V2_X1_0_Weights.DEFAULT
        elif weights_choice == 'IMAGENET1K_V1':
            weights_enum = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
        model = models.shufflenet_v2_x1_0(weights=weights_enum)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model_name = "ShuffleNet-V2-x1.0"
        
    elif model_type == 'efficientnet':
        # EfficientNet-B0
        weights_enum = None
        if weights_choice == 'DEFAULT':
            weights_enum = models.EfficientNet_B0_Weights.DEFAULT
        elif weights_choice == 'IMAGENET1K_V1':
            weights_enum = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights_enum)
        # Replace classifier: EfficientNet has classifier[1] as Linear
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        model_name = "EfficientNet-B0"
        
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose 'convnext' or 'shufflenet'.")
    
    return model, model_name, weights_enum

model, model_name_str, weights_enum = create_model(HP['model_type'], HP['weights'], num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = nn.CrossEntropyLoss()
# Add weight decay for regularization
optimizer = optim.Adam(model.parameters(), lr=HP['learning_rate'], weight_decay=HP['weight_decay'])

# Learning rate scheduler
# Some torch versions don't support 'verbose' in ReduceLROnPlateau
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode=HP['scheduler_mode'],
    factor=HP['scheduler_factor'],
    patience=HP['scheduler_patience']
)

# Early stopping variables
best_val_acc = 0.0
patience_counter = 0
early_stop_patience = HP['early_stop_patience']

# Track training history
epoch_history = []

print(f"Model Architecture: {model_name_str}")
print(f"Number of classes: {num_classes}")
print(f"Classes: {train_dataset.classes}")
print(f"Training with {len(train_dataset)} samples")
print(f"Validating with {len(val_dataset)} samples")
print(f"Augmentation: {'ENABLED' if HP['use_augmentation'] else 'DISABLED'}")
print(f"Hyperparameters: {HP}")
print(f"Model will be saved as: {model_path}\n")

# Training loop with validation monitoring
num_epochs = HP['num_epochs']
for epoch in range(num_epochs):
    # Training phase
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    batch_count = len(train_loader)
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Batch-level progress meter
        progress = ((batch_idx + 1) / batch_count) * 100
        print(f"\rEpoch {epoch+1}/{num_epochs} — Train progress: {batch_idx+1}/{batch_count} ({progress:.1f}%)", end="")
    
    train_acc = 100. * correct / total
    avg_loss = running_loss / len(train_loader)
    print("")
    
    # Validation phase
    model.eval()
    val_correct = 0
    val_total = 0
    val_loss = 0.0
    
    with torch.no_grad():
        val_batch_count = len(val_loader)
        for val_batch_idx, (inputs, labels) in enumerate(val_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
            # Validation progress meter
            val_progress = ((val_batch_idx + 1) / val_batch_count) * 100
            print(f"\rEpoch {epoch+1}/{num_epochs} — Val progress: {val_batch_idx+1}/{val_batch_count} ({val_progress:.1f}%)", end="")
    
    val_acc = 100. * val_correct / val_total
    val_avg_loss = val_loss / len(val_loader)
    print("")
    
    print(f"Epoch {epoch+1:2d} | Train: {train_acc:5.1f}% (loss: {avg_loss:.3f}) | Val: {val_acc:5.1f}% (loss: {val_avg_loss:.3f})")
    
    # Store epoch metrics
    epoch_history.append({
        'epoch': epoch + 1,
        'train_acc': train_acc,
        'train_loss': avg_loss,
        'val_acc': val_acc,
        'val_loss': val_avg_loss
    })
    
    # Learning rate scheduling
    scheduler.step(val_acc)

    # Early stopping logic and save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), model_path)
        print(f"  → New best validation accuracy: {val_acc:.1f}%")
    else:
        patience_counter += 1
        
    # Stop if validation performance hasn't improved
    if patience_counter >= early_stop_patience:
        print(f"\nEarly stopping at epoch {epoch+1}")
        break
    
print(f"\nBest validation accuracy: {best_val_acc:.1f}%")
print(f"Best model saved as '{model_path}'")

# Load best model for final evaluation
model.load_state_dict(torch.load(model_path))
model.eval()

metrics = evaluate_model(model, val_loader, train_dataset.classes, device)

overall = metrics["overall"]
per_class = metrics["per_class"]
conf = metrics["confusion_matrix"]

print("\nFinal validation metrics:")
print(f"  Accuracy:        {overall['accuracy']:.2f}% ({overall['correct']}/{overall['total']})")
print(f"  Macro Precision: {overall['macro_precision']:.2f}%")
print(f"  Macro Recall:    {overall['macro_recall']:.2f}%")
print(f"  Macro F1:        {overall['macro_f1']:.2f}%")

print("\nPer-class metrics:")
for c in per_class:
    print(f"  {c['name']}: P={c['precision']:.2f}% R={c['recall']:.2f}% F1={c['f1']:.2f}% (support={c['support']})")

print("\nConfusion matrix (rows=actual, cols=predicted):")
print(format_confusion_matrix(conf, train_dataset.classes))

# Save training summary to txt file
summary_path = model_path.replace('.pth', '_training_summary.txt')
with open(summary_path, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("TRAINING SUMMARY\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Model File: {model_name}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("DATASET CONFIGURATION\n")
    f.write("-" * 80 + "\n")
    f.write(f"Training Dataset: {DATASET_FOLDER}\n")
    f.write(f"Validation Dataset: {VALIDATION_DATASET}\n")
    f.write(f"Augmentation Used: {HP['use_augmentation']}\n")
    f.write(f"Number of Classes: {num_classes}\n")
    f.write(f"Classes: {', '.join(train_dataset.classes)}\n")
    f.write(f"Training Samples: {len(train_dataset)}\n")
    f.write(f"Validation Samples: {len(val_dataset)}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("MODEL ARCHITECTURE\n")
    f.write("-" * 80 + "\n")
    f.write(f"Base Model: {model_name_str}\n")
    f.write(f"Model Type: {HP['model_type']}\n")
    f.write(f"Pretrained Weights: {weights_enum}\n")
    if HP['model_type'] == 'convnext':
        f.write(f"Final Layer: Linear({model.classifier[2].in_features}, {num_classes})\n")
    elif HP['model_type'] == 'shufflenet':
        f.write(f"Final Layer: Linear({model.fc.in_features}, {num_classes})\n")
    elif HP['model_type'] == 'efficientnet':
        f.write(f"Final Layer: Linear({model.classifier[1].in_features}, {num_classes})\n")
    f.write(f"Device: {device}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("TRAINING HYPERPARAMETERS\n")
    f.write("-" * 80 + "\n")
    f.write(f"Optimizer: Adam\n")
    f.write(f"Learning Rate: {HP['learning_rate']}\n")
    f.write(f"Weight Decay: {HP['weight_decay']}\n")
    f.write(f"Batch Size: {HP['batch_size']}\n")
    f.write(f"Max Epochs: {HP['num_epochs']}\n")
    f.write(f"Loss Function: CrossEntropyLoss\n")
    f.write(f"Scheduler: ReduceLROnPlateau (mode=max, factor=0.5, patience=3)\n")
    f.write(f"Early Stopping Patience: {early_stop_patience}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("TRAINING HISTORY\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Epoch':<8} {'Train Acc':<12} {'Train Loss':<12} {'Val Acc':<12} {'Val Loss':<12}\n")
    f.write("-" * 80 + "\n")
    for epoch_data in epoch_history:
        f.write(f"{epoch_data['epoch']:<8} {epoch_data['train_acc']:<12.2f} {epoch_data['train_loss']:<12.4f} {epoch_data['val_acc']:<12.2f} {epoch_data['val_loss']:<12.4f}\n")
    f.write("\n")
    
    f.write("-" * 80 + "\n")
    f.write("FINAL RESULTS\n")
    f.write("-" * 80 + "\n")
    f.write(f"Best Validation Accuracy: {best_val_acc:.2f}%\n")
    f.write(f"Total Epochs Trained: {len(epoch_history)}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("VALIDATION METRICS\n")
    f.write("-" * 80 + "\n")
    f.write(f"Accuracy: {overall['accuracy']:.2f}% ({overall['correct']}/{overall['total']})\n")
    f.write(f"Macro Precision: {overall['macro_precision']:.2f}%\n")
    f.write(f"Macro Recall: {overall['macro_recall']:.2f}%\n")
    f.write(f"Macro F1: {overall['macro_f1']:.2f}%\n\n")

    f.write("-" * 80 + "\n")
    f.write("PER-CLASS METRICS (validation set)\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Class Name':<40} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<8}\n")
    f.write("-" * 80 + "\n")
    for c in per_class:
        f.write(f"{c['name']:<40} {c['precision']:<12.2f} {c['recall']:<12.2f} {c['f1']:<12.2f} {c['support']:<8}\n")
    f.write("-" * 80 + "\n")

    f.write("\n" + "-" * 80 + "\n")
    f.write("CONFUSION MATRIX (rows=actual, cols=predicted)\n")
    f.write("-" * 80 + "\n")
    f.write(format_confusion_matrix(conf, train_dataset.classes))

print(f"\nTraining summary saved as '{summary_path}'")

# Save confusion matrix image next to the summary
cm_img_path = summary_path.replace('_training_summary.txt', '_confusion_matrix.png')
save_confusion_matrix_plot(conf, train_dataset.classes, cm_img_path, title=f"Confusion Matrix — {model_name}")
print(f"Confusion matrix image saved to: {cm_img_path}")