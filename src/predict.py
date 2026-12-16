"""Inference script for a trained MediscanAI classifier artifact."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import IMAGE_EXTENSIONS, MODELS_DIR, TARGET_IMAGE_SIZE
from src.preprocess import extract_image_features, letterbox_rgb


def predict_images(
    input_path: Path,
    model_path: Path = MODELS_DIR / "classifier.pkl",
) -> list[dict[str, Any]]:
    """Run prediction on a single image file or a directory of images."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run src.train with aligned labels first."
        )

    with model_path.open("rb") as fh:
        artifact = pickle.load(fh)
    pipeline = artifact["pipeline"]
    classes: list[str] = artifact["classes"]

    if input_path.is_file():
        image_paths = [input_path]
    elif input_path.is_dir():
        image_paths = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if not image_paths:
        return []

    feats = []
    for path in image_paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read image: {path}")
        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed = letterbox_rgb(rgb, TARGET_IMAGE_SIZE)
        feats.append(extract_image_features(processed, orig_w=orig_w, orig_h=orig_h))

    X = np.vstack(feats)
    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)

    outputs: list[dict[str, Any]] = []
    for path, pred, prob_row in zip(image_paths, preds, probs):
        outputs.append(
            {
                "file": path.name,
                "predicted_class": str(pred),
                "probabilities": {
                    cls: round(float(p), 4) for cls, p in zip(classes, prob_row)
                },
            }
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict skin lesion classes.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "classifier.pkl")
    args = parser.parse_args()

    predictions = predict_images(args.input_path, args.model)
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
