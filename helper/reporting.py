from datetime import datetime
from helper.metrics import format_confusion_matrix, save_confusion_matrix_plot


def write_training_summary(
    summary_path: str,
    model_name: str,
    train_dataset_path: str,
    val_dataset_path: str,
    use_augmentation: bool,
    augmentation_params: dict | None,
    batch_size: int,
    max_epochs: int,
    phase2_start_epoch: int,
    loss_phase1: str,
    loss_phase2: str,
    focal_gamma_phase1: float,
    focal_gamma_phase2: float,
    lr_phase1: float,
    wd_phase1: float,
    lr_phase2: float,
    wd_phase2: float,
    scheduler_mode: str,
    scheduler_factor: float,
    scheduler_patience: int,
    num_classes: int,
    classes: list,
    train_count: int,
    val_count: int,
    base_model_name: str,
    model_type: str,
    weights_enum,
    device,
    model,
    early_stop_patience: int,
    overall: dict,
    per_class: list,
    conf
) -> str:
    
    """Write the training summary file and return the path."""
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TRAINING SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model File: {model_name}\n\n")

        f.write("-" * 80 + "\n")
        f.write("DATASET CONFIGURATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Training Dataset: {train_dataset_path}\n")
        f.write(f"Validation Dataset: {val_dataset_path}\n")
        f.write(f"Augmentation Used: {use_augmentation}\n")
        if use_augmentation and augmentation_params:
            f.write("Augmentation Parameters:\n")
            for k, v in augmentation_params.items():
                f.write(f"  {k}: {v}\n")
        f.write(f"Number of Classes: {num_classes}\n")
        f.write(f"Classes: {', '.join(classes)}\n")
        f.write(f"Training Samples: {train_count}\n")
        f.write(f"Validation Samples: {val_count}\n\n")

        f.write("-" * 80 + "\n")
        f.write("MODEL ARCHITECTURE\n")
        f.write("-" * 80 + "\n")
        f.write(f"Base Model: {base_model_name}\n")
        f.write(f"Pretrained Weights: {weights_enum}\n")
        if model_type == 'convnext':
            f.write(f"Final Layer: Linear({model.classifier[2].in_features}, {num_classes})\n")
        elif model_type == 'shufflenet':
            f.write(f"Final Layer: Linear({model.fc.in_features}, {num_classes})\n")
        elif model_type == 'efficientnet':
            f.write(f"Final Layer: Linear({model.classifier[1].in_features}, {num_classes})\n")
        f.write(f"Device: {device}\n\n")

        f.write("-" * 80 + "\n")
        f.write("TRAINING HYPERPARAMETERS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Optimizer: AdamW\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Max Epochs: {max_epochs}\n")
        f.write(f"Phase 2 Start Epoch: {phase2_start_epoch} (-1 disables auto switch)\n")
        f.write("Phase 1:\n")
        f.write(f"  Loss: {loss_phase1} (gamma={focal_gamma_phase1})\n")
        f.write(f"  LR: {lr_phase1}\n")
        f.write(f"  WD: {wd_phase1}\n")
        f.write("  Backbone: frozen\n")
        f.write("Phase 2:\n")
        f.write(f"  Loss: {loss_phase2} (gamma={focal_gamma_phase2})\n")
        f.write(f"  LR: {lr_phase2}\n")
        f.write(f"  WD: {wd_phase2}\n")
        f.write("  Backbone: unfrozen\n")
        f.write(
            "Scheduler: ReduceLROnPlateau "
            f"(mode={scheduler_mode}, factor={scheduler_factor}, patience={scheduler_patience})\n"
        )
        f.write(f"Early Stopping Patience: {early_stop_patience}\n\n")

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
        f.write(f"{'Class Name':<30} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<8}\n")
        f.write("-" * 80 + "\n")
        for c in per_class:
            f.write(f"{c['name']:<30} {c['precision']:<12.2f} {c['recall']:<12.2f} {c['f1']:<12.2f} {c['support']:<8}\n")
        f.write("-" * 80 + "\n\n")

        f.write("-" * 80 + "\n")
        f.write("CONFUSION MATRIX (rows=actual, cols=predicted)\n")
        f.write("-" * 80 + "\n")
        f.write(format_confusion_matrix(conf, classes))
    return summary_path


def save_confusion_matrix_image(summary_path: str, conf, class_names: list, model_name: str) -> str:
    cm_img_path = summary_path.replace('_training_summary.txt', '_confusion_matrix.png')
    save_confusion_matrix_plot(conf, class_names, cm_img_path, title=f"Confusion Matrix — {model_name}")
    return cm_img_path
