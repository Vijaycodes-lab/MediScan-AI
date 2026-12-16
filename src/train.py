"""Supervised lesion classifier training pipeline (runs once ground-truth labels are aligned)."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR
from src.preprocess import load_optional_labels


def align_labeled_features(
    features_path: Path,
    manifest_path: Path,
    label_csv: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align preprocessed training features with available ground-truth labels."""
    data = np.load(features_path, allow_pickle=False)
    X_train = data["X_train"]
    train_ids = [str(x) for x in data["train_ids"]]

    labels_map: dict[str, str] = {}
    if label_csv is not None:
        labels_map = load_optional_labels(label_csv)
    elif manifest_path.exists():
        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        for _, row in manifest.iterrows():
            if row["split"] == "train" and str(row["label"]).strip():
                labels_map[str(row["image_id"])] = str(row["label"]).strip()

    indices = [i for i, img_id in enumerate(train_ids) if img_id in labels_map]
    if not indices:
        return np.empty((0, X_train.shape[1]), dtype=np.float32), np.empty((0,), dtype=str), []

    X_labeled = X_train[indices]
    y_labeled = np.asarray([labels_map[train_ids[i]] for i in indices])
    matched_ids = [train_ids[i] for i in indices]
    return X_labeled, y_labeled, matched_ids


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Build imbalance-aware baseline classifier pipelines."""
    return {
        "logistic_regression_balanced": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "random_forest_balanced": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_supervised(
    features_path: Path = PROCESSED_DIR / "features.npz",
    manifest_path: Path = PROCESSED_DIR / "manifest.csv",
    label_csv: Path | None = None,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate candidate classifiers with StratifiedKFold and save the best model."""
    X, y, matched_ids = align_labeled_features(features_path, manifest_path, label_csv)
    if len(y) == 0:
        raise ValueError(
            "No aligned ground-truth labels found for training images. "
            "Provide a matching CSV via --label-csv before running supervised training."
        )

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes for classification, found: {classes.tolist()}")

    effective_splits = min(n_splits, int(counts.min()))
    if effective_splits < 2:
        raise ValueError(
            f"Smallest class has {int(counts.min())} sample(s); need >= 2 for cross-validation."
        )

    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=RANDOM_SEED)
    candidates = build_candidate_pipelines()
    results: dict[str, Any] = {}
    best_name = ""
    best_macro_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for name, pipe in candidates.items():
        y_pred = cross_val_predict(pipe, X, y, cv=cv)
        macro_f1 = float(f1_score(y, y_pred, average="macro"))
        bal_acc = float(balanced_accuracy_score(y, y_pred))
        acc = float(accuracy_score(y, y_pred))
        results[name] = {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "confusion_matrix": confusion_matrix(y, y_pred, labels=classes).tolist(),
            "classification_report": classification_report(
                y, y_pred, labels=classes, output_dict=True, zero_division=0
            ),
        }
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    best_pipeline.fit(X, y)

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "classifier.pkl"
    with model_path.open("wb") as fh:
        pickle.dump(
            {
                "pipeline": best_pipeline,
                "classes": classes.tolist(),
                "model_name": best_name,
            },
            fh,
        )

    summary = {
        "best_model": best_name,
        "best_macro_f1": round(best_macro_f1, 4),
        "samples_used": len(matched_ids),
        "classes": classes.tolist(),
        "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
        "cv_splits": effective_splits,
        "candidates": results,
        "model_path": str(model_path),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "training_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skin lesion classifier.")
    parser.add_argument("--features", type=Path, default=PROCESSED_DIR / "features.npz")
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--label-csv", type=Path, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    try:
        summary = train_supervised(
            features_path=args.features,
            manifest_path=args.manifest,
            label_csv=args.label_csv,
            n_splits=args.n_splits,
        )
        print(json.dumps(summary, indent=2))
    except ValueError as exc:
        print(f"TRAINING BLOCKED: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
