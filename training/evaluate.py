"""Validation and held-out test evaluation for MediScan AI MobileNetV2."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.config import MODELS_DIR, REPORTS_DIR, TARGET_IMAGE_SIZE
from training.model import load_trained_checkpoint
from training.preprocess import (
    ISIC2016BinaryDataset,
    SPLITS_DIR,
    build_transforms,
    prepare_splits,
)


def evaluate_split(
    model: torch.nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    threshold: float = 0.5,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute binary classification metrics on a single split."""
    ds = ISIC2016BinaryDataset(df, transform=build_transforms(False, TARGET_IMAGE_SIZE))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for images, targets, _ in loader:
            logits = model(images.to(device))
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            probs_list.append(probs)
            targets_list.append(targets.numpy().ravel())

    y_prob = np.concatenate(probs_list)
    y_true = np.concatenate(targets_list).astype(int)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "samples": int(len(y_true)),
        "benign_count": int((y_true == 0).sum()),
        "malignant_count": int((y_true == 1).sum()),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_malignant": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_malignant": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "specificity_benign": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_malignant": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": {
            "labels": ["Benign (0)", "Malignant (1)"],
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def save_confusion_matrices_plot(
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Save side-by-side validation and test confusion matrix heatmaps."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=140)
    for ax, title, metrics in [
        (axes[0], "Validation Split (180)", val_metrics),
        (axes[1], "Held-Out Test Split (379)", test_metrics),
    ]:
        cm = np.array(metrics["confusion_matrix"]["matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Benign", "Pred Malignant"])
        ax.set_yticklabels(["True Benign", "True Malignant"])
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_evaluation(
    checkpoint_path: Path = MODELS_DIR / "best_model.pth",
    splits_dir: Path = SPLITS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Evaluate trained checkpoint separately on validation and held-out test splits."""
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"
    if not val_csv.exists() or not test_csv.exists():
        _, val_df, test_df = prepare_splits(splits_dir=splits_dir)
    else:
        val_df = pd.read_csv(val_csv)
        test_df = pd.read_csv(test_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_trained_checkpoint(checkpoint_path, device=device)
    threshold = float(checkpoint.get("threshold", 0.5))

    val_metrics = evaluate_split(model, val_df, device=device, threshold=threshold)
    test_metrics = evaluate_split(model, test_df, device=device, threshold=threshold)

    payload = {
        "checkpoint_path": str(checkpoint_path),
        "architecture": checkpoint.get("architecture", "mobilenet_v2"),
        "best_epoch": checkpoint.get("best_epoch"),
        "validation_results": val_metrics,
        "held_out_test_results": test_metrics,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    save_confusion_matrices_plot(
        val_metrics, test_metrics, reports_dir / "confusion_matrices.png"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MobileNetV2 on ISIC 2016 validation and test sets.")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best_model.pth")
    args = parser.parse_args()

    result = run_evaluation(checkpoint_path=args.checkpoint)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
