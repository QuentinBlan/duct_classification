from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from datetime import datetime
import os
import argparse

from helper.metrics import evaluate_model, format_confusion_matrix, save_confusion_matrix_plot
from helper.reporting import write_training_summary, save_confusion_matrix_image
from helper.losses import FocalLoss
from helper.models import create_model
from helper.transforms import build_transforms
from helper.backbone import freeze_backbone_params, set_backbone_trainable

# =======================
# Hyperparameters (edit)
# =======================
HP = {
    'use_augmentation': False,
    'batch_size': 32,
    'max_epochs': 50,

    # Phase 2 start condition
    'phase2_start_epoch': 0,   #-1 to disable phase 2 (always frozen backbone)

    # Phase 1 hyperparameters (frozen backbone)
    'loss_phase1': 'cross_entropy',  # options: cross_entropy, focal
    'focal_gamma_phase1': 1.0, # only used if loss_phase1 is 'focal'
    'lr_phase1': 1e-3,
    'wd_phase1': 1e-4,

    # Phase 2 hyperparameters (unfrozen backbone)
    'loss_phase2': 'cross_entropy',  # options: cross_entropy, focal
    'focal_gamma_phase2': 1.0,
    'lr_phase2': 1e-4,
    'wd_phase2': 1e-4,
    'scheduler_mode': 'max',  # options: 'min' or 'max'
    'scheduler_factor': 0.5,
    'scheduler_patience': 3,
    'early_stop_patience': 10,

    # Augmentation parameters
    'resize_resolution': (224, 224),
    'rotation_degrees': 5,
    'brightness': 0.3,
    'contrast': 0.3,
    'saturation': 0.2,
    'perspective_distortion': 0.15,
    'blur_kernel_size': 3,
    'blur_sigma': (0.1, 1.0),

    # Model configuration
    'weights': 'DEFAULT',  # options: 'DEFAULT', 'IMAGENET1K_V1', or None
    'model_type': 'convnext',  # options: 'convnext', 'shufflenet', 'efficientnet'
}

# Dataset configuration (defaults)
DEFAULT_TRAIN_DATASET = "datasets_train\Session_20251217_103456\Session_20251217_103456_noised_small"
DEFAULT_VALIDATION_DATASET = "datasets_test/real_17_12/real_valid_17_12_small_2"

models_dir = "trained_models"
os.makedirs(models_dir, exist_ok=True)

def main(hp_override=None, train_dataset_path=None, val_dataset_path=None, resume_from=None):
    # Use overrides if provided, otherwise fall back to defaults
    hp = {**HP, **(hp_override or {})}
    train_path = train_dataset_path or DEFAULT_TRAIN_DATASET
    val_path = val_dataset_path or DEFAULT_VALIDATION_DATASET
    
    # Create unique model name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"pipe_classifier_{timestamp}.pth"
    model_path = os.path.join(models_dir, model_name)

    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    transform_train, transform_val = build_transforms(hp, mean_std)
    
    train_dataset = datasets.ImageFolder(train_path, transform=transform_train)
    val_dataset = datasets.ImageFolder(val_path, transform=transform_val)

    x, y = train_dataset[0]
    print(x.shape, x.min().item(), x.max().item()) #DEBUG

    # Use full augmented dataset for training, full original dataset for validation
    train_loader = DataLoader(train_dataset, batch_size=hp['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=hp['batch_size'], num_workers=4, pin_memory=True)

    num_classes = len(train_dataset.classes)

    model, model_name_str, weights_enum = create_model(hp['model_type'], hp['weights'], num_classes)

    # Try to use GPU !!!!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load pretrained checkpoint if provided
    if resume_from:
        if os.path.exists(resume_from):
            print(f"Loading checkpoint from: {resume_from}")
            model.load_state_dict(torch.load(resume_from, map_location=device, weights_only=True))
            print("✓ Checkpoint loaded successfully")
        else:
            print(f"Warning: checkpoint file '{resume_from}' not found. Starting from scratch.")

    # EfficientNet-specific hyperparameters and loss overrides
    if hp['model_type'].lower() == 'efficientnet':
        hp['lr_phase1'] = 3e-4
        hp['lr_phase2'] = 1e-5
        hp['wd_phase1'] = 1e-5
        hp['wd_phase2'] = 1e-5
        hp['loss_phase1'] = 'cross_entropy'
        hp['loss_phase2'] = 'cross_entropy'

    # ShuffleNet-specific: skip Phase 1 entirely
    if hp['model_type'].lower() == 'shufflenet':
        hp['phase2_start_epoch'] = 0

    def build_loss(kind: str, gamma: float):
        kind_l = kind.lower()
        if kind_l in ("cross_entropy", "crossentropy", "ce"):
            return nn.CrossEntropyLoss()
        if kind_l == "focal":
            return FocalLoss(gamma=gamma)
        raise ValueError(f"Unsupported loss '{kind}'")

    # ALWAYS use CrossEntropyLoss for validation (even in Phase 2)
    val_criterion = nn.CrossEntropyLoss()

    # Initialize Phase 1 settings (frozen backbone, no scheduler)
    freeze_backbone_params(model, hp['model_type'])
    
    # Explicitly freeze BatchNorm layers in Phase (specific to EfficientNet)
    def freeze_bn(m):
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

    model.apply(freeze_bn)
    criterion = build_loss(hp['loss_phase1'], hp['focal_gamma_phase1'])
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=hp['lr_phase1'], weight_decay=hp['wd_phase1'])
    scheduler = None
    current_phase = 1

    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = hp['early_stop_patience']
    epoch_history = []

    print(f"Training dataset: {train_path}")
    print(f"Validation dataset: {val_path}")
    print(f"Model Architecture: {model_name_str}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Training with {len(train_dataset)} samples")
    print(f"Validating with {len(val_dataset)} samples")
    print(f"Augmentation: {'ENABLED' if hp['use_augmentation'] else 'DISABLED'}")
    print(f"Phase 2 will start at epoch {hp['phase2_start_epoch'] + 1}")
    print(f"Phase 1 loss: {hp['loss_phase1']} (gamma={hp['focal_gamma_phase1']})")
    print(f"Phase 2 loss: {hp['loss_phase2']} (gamma={hp['focal_gamma_phase2']})")
    print(f"Hyperparameters: {hp}")
    print(f"Model will be saved as: {model_path}\n")

    max_epochs = hp['max_epochs']
    phase2_start_epoch = hp['phase2_start_epoch']

    try:
        for epoch in range(max_epochs):

            # Check to transition to Phase 2
            if current_phase == 1 and phase2_start_epoch >= 0 and epoch >= phase2_start_epoch:
                print(f"\n→ Transitioning to Phase 2 at epoch {epoch + 1}")
                print(f"  Unfreezing backbone, switching to loss='{hp['loss_phase2']}'\n")

                # Clean up Phase 1 optimizer before Phase 2 transition
                del optimizer
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

                # Unfreeze backbone and set up Phase 2 optimizer, criterion, scheduler
                set_backbone_trainable(model, hp['model_type'], True)
                criterion = build_loss(hp['loss_phase2'], hp['focal_gamma_phase2'])
                trainable_params = [p for p in model.parameters() if p.requires_grad]
                # Use SGD for ShuffleNet, AdamW for others
                if hp['model_type'].lower() == 'shufflenet':
                    optimizer = optim.SGD(
                        trainable_params,
                        lr=0.01,
                        momentum=0.9,
                        weight_decay=1e-4
                    )
                else:
                    optimizer = optim.AdamW(trainable_params, lr=hp['lr_phase2'], weight_decay=hp['wd_phase2'])

                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode=hp['scheduler_mode'],
                    factor=hp['scheduler_factor'],
                    patience=hp['scheduler_patience']
                )

                patience_counter = 0 # reset patience counter for early stopping
                current_phase = 2

            # Training loop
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
                progress = ((batch_idx + 1) / batch_count) * 100
                print(f"\rEpoch {epoch+1}/{max_epochs} — Train progress: {batch_idx+1}/{batch_count} ({progress:.1f}%)", end="")

            train_acc = 100. * correct / total
            avg_loss = running_loss / len(train_loader)
            print("")

            # Validation loop
            model.eval()
            val_correct = 0
            val_total = 0
            val_loss = 0.0
            with torch.no_grad():
                val_batch_count = len(val_loader)
                for val_batch_idx, (inputs, labels) in enumerate(val_loader):
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    val_loss += val_criterion(outputs, labels).item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
                    val_progress = ((val_batch_idx + 1) / val_batch_count) * 100
                    print(f"\rEpoch {epoch+1}/{max_epochs} — Val progress: {val_batch_idx+1}/{val_batch_count} ({val_progress:.1f}%)", end="")

            val_acc = 100. * val_correct / val_total
            val_avg_loss = val_loss / len(val_loader)
            print("")
            print(f"Epoch {epoch+1:2d} | Train: {train_acc:5.1f}% (loss: {avg_loss:.3f}) | Val: {val_acc:5.1f}% (loss: {val_avg_loss:.3f})")
            epoch_history.append({
                'epoch': epoch + 1,
                'train_acc': train_acc,
                'train_loss': avg_loss,
                'val_acc': val_acc,
                'val_loss': val_avg_loss
            })
            if scheduler is not None:
                scheduler.step(val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), model_path)
                print(f"  → New best validation accuracy: {val_acc:.1f}%")
            else:
                patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving progress and evaluating best model...")
        interrupted = True

    # Ensure we have a checkpoint saved (best or latest)
    if not os.path.exists(model_path):
        torch.save(model.state_dict(), model_path)
        print("Saved current model checkpoint (no best found).")

    # Persist epoch history to CSV
    history_csv = model_path.replace('.pth', '_epoch_history.csv')
    try:
        with open(history_csv, 'w') as hf:
            hf.write('epoch,train_acc,train_loss,val_acc,val_loss\n')
            for row in epoch_history:
                hf.write(f"{row['epoch']},{row['train_acc']:.4f},{row['train_loss']:.6f},{row['val_acc']:.4f},{row['val_loss']:.6f}\n")
        print(f"Epoch history saved to '{history_csv}'")
    except Exception as e:
        print(f"Warning: failed to save epoch history CSV: {e}")

    print(f"\nBest validation accuracy: {best_val_acc:.1f}%")
    print(f"Best model saved as '{model_path}'")

    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    metrics = evaluate_model(model, val_loader, train_dataset.classes, device)

    overall = metrics["overall"]
    per_class = metrics["per_class"]
    conf = metrics["confusion_matrix"]

    # Save training summary report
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

    # Save training summary report
    summary_path = model_path.replace('.pth', '_training_summary.txt')
    aug_params = None
    if hp['use_augmentation']:
        aug_params = {
            'resize_resolution': hp['resize_resolution'],
            'rotation_degrees': hp['rotation_degrees'],
            'brightness': hp['brightness'],
            'contrast': hp['contrast'],
            'saturation': hp['saturation'],
            'perspective_distortion': hp['perspective_distortion'],
            'blur_kernel_size': hp['blur_kernel_size'],
            'blur_sigma': hp['blur_sigma'],
        }
    write_training_summary(
        summary_path,
        model_name,
        train_path,
        val_path,
        hp['use_augmentation'],
        aug_params,
        hp['batch_size'],
        hp['max_epochs'],
        hp['phase2_start_epoch'],
        hp['loss_phase1'],
        hp['loss_phase2'],
        hp['focal_gamma_phase1'],
        hp['focal_gamma_phase2'],
        hp['lr_phase1'],
        hp['wd_phase1'],
        hp['lr_phase2'],
        hp['wd_phase2'],
        hp['scheduler_mode'],
        hp['scheduler_factor'],
        hp['scheduler_patience'],
        num_classes,
        train_dataset.classes,
        len(train_dataset),
        len(val_dataset),
        model_name_str,
        hp['model_type'],
        weights_enum,
        device,
        model,
        early_stop_patience,
        overall,
        per_class,
        conf,
    )
    print(f"\nTraining summary saved as '{summary_path}'")

    cm_img_path = save_confusion_matrix_image(summary_path, conf, train_dataset.classes, model_name)
    print(f"Confusion matrix image saved to: {cm_img_path}")


if __name__ == '__main__':
    # Windows multiprocessing safety for DataLoader workers
    try:
        import multiprocessing as mp
        mp.freeze_support()
    except Exception:
        pass
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train pipe classifier model')
    parser.add_argument('--train-dataset', type=str, default=None,
                        help=f'Path to training dataset (default: {DEFAULT_TRAIN_DATASET})')
    parser.add_argument('--val-dataset', type=str, default=None,
                        help=f'Path to validation dataset (default: {DEFAULT_VALIDATION_DATASET})')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size for training')
    parser.add_argument('--max-epochs', type=int, default=None,
                        help='Maximum number of training epochs')
    parser.add_argument('--phase2-start-epoch', type=int, default=None,
                        help='Epoch at which to transition to Phase 2')
    parser.add_argument('--lr-phase1', type=float, default=None,
                        help='Learning rate for Phase 1')
    parser.add_argument('--lr-phase2', type=float, default=None,
                        help='Learning rate for Phase 2')
    parser.add_argument('--loss-phase1', type=str, default=None,
                        help='Loss for Phase 1 (cross_entropy or focal)')
    parser.add_argument('--loss-phase2', type=str, default=None,
                        help='Loss for Phase 2 (cross_entropy or focal)')
    parser.add_argument('--focal-gamma-phase1', type=float, default=None,
                        help='Focal gamma for Phase 1 (when using focal)')
    parser.add_argument('--focal-gamma-phase2', type=float, default=None,
                        help='Focal gamma for Phase 2 (when using focal)')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Path to checkpoint (.pth) to resume training from')
    args = parser.parse_args()
    
    # Build HP override dict from command-line args
    hp_override = {}
    if args.batch_size is not None:
        hp_override['batch_size'] = args.batch_size
    if args.max_epochs is not None:
        hp_override['max_epochs'] = args.max_epochs
    if args.phase2_start_epoch is not None:
        hp_override['phase2_start_epoch'] = args.phase2_start_epoch
    if args.lr_phase1 is not None:
        hp_override['lr_phase1'] = args.lr_phase1
    if args.lr_phase2 is not None:
        hp_override['lr_phase2'] = args.lr_phase2
    if args.loss_phase1 is not None:
        hp_override['loss_phase1'] = args.loss_phase1
    if args.loss_phase2 is not None:
        hp_override['loss_phase2'] = args.loss_phase2
    if args.focal_gamma_phase1 is not None:
        hp_override['focal_gamma_phase1'] = args.focal_gamma_phase1
    if args.focal_gamma_phase2 is not None:
        hp_override['focal_gamma_phase2'] = args.focal_gamma_phase2
    
    main(hp_override=hp_override if hp_override else None,
         train_dataset_path=args.train_dataset,
         val_dataset_path=args.val_dataset,
         resume_from=args.resume_from)