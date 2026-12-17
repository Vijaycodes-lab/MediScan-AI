"""Train an optional supervised scope classifier (supported lesion vs other skin conditions).

Requires labeled images of other skin conditions (e.g., acne, eczema, blisters, rashes,
normal skin) placed inside dataset/other_skin_conditions/<condition_name>/*.jpg.
Reuses the frozen ImageNet MobileNetV2 embeddings from models/domain_gate.pt so the
trained scope head adds <50 KB to disk and ~0 MB extra backbone RAM.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import DATASET_DIR, IMAGE_EXTENSIONS, MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from src.inference_service import preprocess_pil_for_inference
from src.mobilenetv2_arch import load_domain_gate_checkpoint
from training.preprocess import SPLITS_DIR

OTHER_SKIN_DIR = DATASET_DIR / "other_skin_conditions"


def train_scope_classifier(
    splits_dir: Path = SPLITS_DIR,
    other_skin_dir: Path = OTHER_SKIN_DIR,
    gate_path: Path = MODELS_DIR / "domain_gate.pt",
    output_path: Path = MODELS_DIR / "scope_classifier.pt",
) -> dict[str, object]:
    """Train a binary scope gate: 1 = supported ISIC lesion, 0 = other skin condition."""
    if not other_skin_dir.exists():
        raise FileNotFoundError(
            f"Missing labeled other-skin-condition folder: {other_skin_dir}. "
            "Add subfolders such as acne/, eczema/, blisters/, rashes/, normal_skin/ "
            "with JPG/PNG images before running training.train_scope."
        )

    other_paths = sorted(
        p for p in other_skin_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(other_paths) < 20:
        raise ValueError(
            f"Found only {len(other_paths)} image(s) in {other_skin_dir}. "
            "Provide at least 20 labeled examples across blisters/rashes/acne/eczema/normal_skin."
        )

    features, _, _ = load_domain_gate_checkpoint(gate_path, device="cpu")
    train_df = pd.read_csv(splits_dir / "train.csv")
    lesion_paths = [Path(p) for p in train_df["image_path"].tolist()]

    def embed(path: Path) -> np.ndarray:
        with Image.open(path) as im:
            im.draft("RGB", (320, 320))
            tensor = preprocess_pil_for_inference(im.convert("RGB"))
        with torch.inference_mode():
            fmap = features(tensor)
            emb = torch.nn.functional.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb[0].numpy().astype(np.float32)

    X_lesion = np.vstack([embed(p) for p in lesion_paths])
    X_other = np.vstack([embed(p) for p in other_paths])
    X = np.vstack([X_lesion, X_other])
    y = np.concatenate([np.ones(len(X_lesion), dtype=int), np.zeros(len(X_other), dtype=int)])

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    probs_cv = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    preds_cv = (probs_cv >= 0.5).astype(int)

    clf.fit(X, y)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "coef": torch.from_numpy(clf.coef_.astype(np.float32)),
            "intercept": torch.from_numpy(clf.intercept_.astype(np.float32)),
            "threshold": 0.5,
            "supported_lesion_samples": len(X_lesion),
            "other_skin_samples": len(X_other),
        },
        output_path,
    )

    metrics = {
        "scope_classifier_path": str(output_path),
        "supported_lesion_samples": len(X_lesion),
        "other_skin_samples": len(X_other),
        "cv_roc_auc": round(float(roc_auc_score(y, probs_cv)), 4),
        "cv_report": classification_report(
            y, preds_cv, target_names=["other_skin", "supported_lesion"], output_dict=True
        ),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "scope_classifier_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skin classification-scope gate.")
    parser.add_argument("--other-skin-dir", type=Path, default=OTHER_SKIN_DIR)
    args = parser.parse_args()
    try:
        print(json.dumps(train_scope_classifier(other_skin_dir=args.other_skin_dir), indent=2))
    except (FileNotFoundError, ValueError) as exc:
        print(f"SCOPE TRAINING REQUIRES LABELED DATA: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
