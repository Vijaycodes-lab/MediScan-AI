"""Training script for MediScan AI MobileNetV2 binary lesion classifier."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from src.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR, TARGET_IMAGE_SIZE
from src.verify_dataset import run_verification
from training.model import build_mobilenetv2_binary
from training.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_pos_weight,
    create_dataloaders,
    prepare_splits,
    set_reproducible_seed,
)


def save_training_curves(history: list[dict[str, float]], output_path: Path) -> None:
    """Save training and validation loss/accuracy plots."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(h["epoch"]) for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(epochs, [h["train_acc"] for h in history], marker="o", label="Train Acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], marker="s", label="Val Acc")
    axes[1].plot(epochs, [h["val_malignant_recall"] for h in history], marker="^", label="Val Malignant Recall")
    axes[1].set_title("Accuracy & Malignant Recall")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> dict[str, float]:
    """Execute one training or evaluation epoch."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.set_grad_enabled(is_train):
        for images, targets, _ in loader:
            images = images.to(device)
            targets = targets.to(device).unsqueeze(1)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
            y_true = targets.detach().cpu().numpy().ravel()

            total_loss += float(loss.item()) * images.size(0)
            all_probs.append(probs)
            all_targets.append(y_true)

    probs_np = np.concatenate(all_probs)
    targets_np = np.concatenate(all_targets).astype(int)
    preds_np = (probs_np >= 0.5).astype(int)

    avg_loss = total_loss / max(1, len(targets_np))
    acc = float((preds_np == targets_np).mean())
    malignant_recall = float(recall_score(targets_np, preds_np, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(targets_np, preds_np, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(targets_np, probs_np)) if len(np.unique(targets_np)) == 2 else 0.0

    return {
        "loss": avg_loss,
        "acc": acc,
        "malignant_recall": malignant_recall,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
    }


def train_model(
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 2e-4,
    patience: int = 4,
    seed: int = RANDOM_SEED,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Verify dataset, train MobileNetV2 with early stopping, and save best model."""
    verification = run_verification(save_outputs=True)
    if not verification["alignment"]["ready_for_supervised_training"]:
        raise RuntimeError(
            "Dataset verification failed; cannot start training until ISIC 2016 CSV and images match."
        )

    set_reproducible_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df = prepare_splits(seed=seed)
    train_loader, val_loader, _ = create_dataloaders(
        train_df, val_df, test_df, batch_size=batch_size, image_size=TARGET_IMAGE_SIZE
    )

    pos_weight_val = compute_pos_weight(train_df)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    model = build_mobilenetv2_binary(pretrained=True, freeze_until_block=10, dropout=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, float]] = []

    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "best_model.pth"

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = run_epoch(model, val_loader, criterion, None, device)
        scheduler.step(val_metrics["loss"])

        record = {
            "epoch": float(epoch),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc": round(train_metrics["acc"], 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["acc"], 4),
            "val_malignant_recall": round(val_metrics["malignant_recall"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_roc_auc": round(val_metrics["roc_auc"], 4),
            "epoch_seconds": round(time.time() - ep_start, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={record['train_loss']:.4f} train_acc={record['train_acc']:.4f} | "
            f"val_loss={record['val_loss']:.4f} val_acc={record['val_acc']:.4f} "
            f"val_mal_recall={record['val_malignant_recall']:.4f} val_auc={record['val_roc_auc']:.4f} "
            f"({record['epoch_seconds']:.1f}s)"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": "mobilenet_v2",
                    "image_size": list(TARGET_IMAGE_SIZE),
                    "imagenet_mean": list(IMAGENET_MEAN),
                    "imagenet_std": list(IMAGENET_STD),
                    "class_names": ["Benign", "Malignant"],
                    "threshold": 0.5,
                    "pos_weight": round(pos_weight_val, 4),
                    "best_epoch": best_epoch,
                    "best_val_loss": round(best_val_loss, 4),
                    "best_val_metrics": record,
                    "seed": seed,
                },
                best_model_path,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    total_seconds = round(time.time() - start_time, 2)
    reports_dir.mkdir(parents=True, exist_ok=True)
    history_payload = {
        "architecture": "mobilenet_v2",
        "device": str(device),
        "seed": seed,
        "pos_weight": round(pos_weight_val, 4),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "total_training_seconds": total_seconds,
        "best_model_path": str(best_model_path),
        "history": history,
    }
    (reports_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    save_training_curves(history, reports_dir / "training_curves.png")
    return history_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on ISIC 2016 Task 3.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    result = train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
    print(f"Best model saved to {result['best_model_path']} (epoch {result['best_epoch']}).")


if __name__ == "__main__":
    main()
