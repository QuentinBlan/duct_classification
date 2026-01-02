from typing import List, Dict, Any
import torch
import matplotlib.pyplot as plt


def compute_confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Compute confusion matrix for given predictions and labels."""
    conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(labels.view(-1), preds.view(-1)):
        conf[t.long(), p.long()] += 1
    return conf


def reduce_confusion_matrix(confusions: List[torch.Tensor]) -> torch.Tensor:
    """Sum a list of confusion matrices into one."""
    if not confusions:
        return torch.zeros((0, 0), dtype=torch.int64)
    total = confusions[0].clone()
    for mat in confusions[1:]:
        total += mat
    return total


def compute_metrics(confusion: torch.Tensor, class_names: List[str]) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, f1 (macro) and per-class stats."""
    num_classes = len(class_names)
    total = confusion.sum().item()
    correct = sum(confusion[i, i].item() for i in range(num_classes))
    overall_acc = 100.0 * correct / total if total > 0 else 0.0

    per_class = []
    precisions = []
    recalls = []
    f1s = []

    for i, name in enumerate(class_names):
        tp = confusion[i, i].item()
        fp = confusion[:, i].sum().item() - tp
        fn = confusion[i, :].sum().item() - tp
        support = confusion[i, :].sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        per_class.append({
            "name": name,
            "precision": precision * 100,
            "recall": recall * 100,
            "f1": f1 * 100,
            "support": support,
            "tp": tp,
        })

    macro_precision = (sum(precisions) / num_classes) * 100 if num_classes > 0 else 0.0
    macro_recall = (sum(recalls) / num_classes) * 100 if num_classes > 0 else 0.0
    macro_f1 = (sum(f1s) / num_classes) * 100 if num_classes > 0 else 0.0

    return {
        "overall": {
            "accuracy": overall_acc,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "total": total,
            "correct": correct,
        },
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def evaluate_model(model, loader, class_names: List[str], device, show_progress: bool = False) -> Dict[str, Any]:
    """Run inference over a dataloader and return metrics and confusion matrix."""
    model.eval()
    num_classes = len(class_names)
    confusion_parts: List[torch.Tensor] = []

    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(1)

            confusion_parts.append(compute_confusion_matrix(preds.cpu(), labels.cpu(), num_classes))

            if show_progress:
                progress = ((batch_idx + 1) / len(loader)) * 100
                print(f"\rBatch {batch_idx + 1}/{len(loader)} ({progress:.1f}%)", end="")

    confusion = reduce_confusion_matrix(confusion_parts)
    metrics = compute_metrics(confusion, class_names)
    if show_progress:
        print("")
    return metrics


def format_confusion_matrix(confusion: torch.Tensor, class_names: List[str]) -> str:
    """Return the confusion matrix as CSV text (easy to feed into plotting tools).

    The first column is the actual class label, the remaining columns are predicted counts.
    """
    rows = []
    header = ["class"] + class_names
    rows.append(",".join(header))
    for idx, name in enumerate(class_names):
        row = [name] + [str(confusion[idx, j].item()) for j in range(len(class_names))]
        rows.append(",".join(row))
    return "\n".join(rows)


def save_confusion_matrix_plot(confusion: torch.Tensor, class_names: List[str], out_path: str, title: str | None = None) -> str:
    """Save a confusion matrix heatmap to out_path and return the path.

    - Uses integer counts from `confusion`.
    - Adds class labels to axes and optional title.
    """
    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, num_classes * 0.8), max(5, num_classes * 0.8)))
    im = ax.imshow(confusion.numpy(), cmap="magma")

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    if title:
        ax.set_title("Confusion Matrix")

    # Annotate cells with counts
    for i in range(num_classes):
        for j in range(num_classes):
            val = confusion[i, j].item()
            ax.text(j, i, str(val), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
