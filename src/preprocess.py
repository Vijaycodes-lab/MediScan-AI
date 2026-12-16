"""Deterministic image preprocessing and dermoscopic feature extraction."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import skew

from src.config import (
    IMAGE_EXTENSIONS,
    ISIC2016_TEST_DIR,
    ISIC2016_TRAIN_DIR,
    PROCESSED_DIR,
    TARGET_IMAGE_SIZE,
)

FEATURE_NAMES: list[str] = (
    [f"rgb_{ch}_{stat}" for ch in ("r", "g", "b") for stat in ("mean", "std", "skew", "q25", "q50", "q75")]
    + [f"hsv_{ch}_{stat}" for ch in ("h", "s", "v") for stat in ("mean", "std")]
    + [f"lab_{ch}_{stat}" for ch in ("l", "a", "b") for stat in ("mean", "std")]
    + ["center_border_diff_r", "center_border_diff_g", "center_border_diff_b", "center_border_l2"]
    + ["sobel_mean", "sobel_std", "laplacian_var", "orig_aspect_ratio"]
)


def letterbox_rgb(
    image_rgb: np.ndarray, target_size: tuple[int, int] = TARGET_IMAGE_SIZE
) -> np.ndarray:
    """Resize an RGB image while preserving aspect ratio using black padding."""
    target_w, target_h = target_size
    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas


def extract_image_features(
    image_rgb: np.ndarray, orig_w: int, orig_h: int
) -> np.ndarray:
    """Extract a 38-D color, contrast, and texture feature vector from an RGB image."""
    img_f = image_rgb.astype(np.float32) / 255.0
    feats: list[float] = []

    for ch in range(3):
        vals = img_f[:, :, ch].ravel()
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        ch_std = float(np.std(vals))
        ch_skew = float(skew(vals)) if ch_std > 1e-6 else 0.0
        feats.extend([float(np.mean(vals)), ch_std, ch_skew, float(q25), float(q50), float(q75)])

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    for ch in range(3):
        vals = hsv[:, :, ch]
        feats.extend([float(np.mean(vals)), float(np.std(vals))])

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    for ch in range(3):
        vals = lab[:, :, ch]
        feats.extend([float(np.mean(vals)), float(np.std(vals))])

    h, w = img_f.shape[:2]
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[y0:y1, x0:x1] = True
    center_mean = img_f[center_mask].mean(axis=0)
    border_mean = img_f[~center_mask].mean(axis=0)
    diff = center_mean - border_mean
    feats.extend([float(diff[0]), float(diff[1]), float(diff[2]), float(np.linalg.norm(diff))])

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    feats.extend([float(grad_mag.mean()), float(grad_mag.std()), lap_var, float(orig_w / max(1, orig_h))])

    return np.asarray(feats, dtype=np.float32)


def load_optional_labels(label_csv: Path | None) -> dict[str, str]:
    """Load optional one-hot or single-column label CSV keyed by image ID."""
    if label_csv is None or not label_csv.exists():
        return {}
    df = pd.read_csv(label_csv)
    if "image" not in df.columns:
        return {}
    label_cols = [c for c in df.columns if c != "image"]
    if len(label_cols) == 1:
        return {str(r["image"]): str(r[label_cols[0]]) for _, r in df.iterrows()}

    labels: dict[str, str] = {}
    for _, row in df.iterrows():
        active = [c for c in label_cols if float(row[c]) == 1.0]
        if len(active) == 1:
            labels[str(row["image"])] = active[0]
    return labels


def process_split(
    split_name: str,
    source_dir: Path,
    output_dir: Path,
    target_size: tuple[int, int],
    labels_map: dict[str, str],
) -> tuple[list[dict[str, object]], np.ndarray, list[str]]:
    """Preprocess all images in a split and extract features."""
    split_img_dir = output_dir / "images" / split_name
    split_img_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    records: list[dict[str, object]] = []
    feature_rows: list[np.ndarray] = []
    image_ids: list[str] = []

    for src_path in image_paths:
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {src_path}")
        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed_rgb = letterbox_rgb(rgb, target_size=target_size)

        out_path = split_img_dir / f"{src_path.stem}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR))

        feats = extract_image_features(processed_rgb, orig_w=orig_w, orig_h=orig_h)
        feature_rows.append(feats)
        image_ids.append(src_path.stem)

        records.append(
            {
                "image_id": src_path.stem,
                "split": split_name,
                "source_path": str(src_path),
                "processed_path": str(out_path),
                "orig_width": orig_w,
                "orig_height": orig_h,
                "target_width": target_size[0],
                "target_height": target_size[1],
                "label": labels_map.get(src_path.stem, ""),
            }
        )

    feature_matrix = (
        np.vstack(feature_rows)
        if feature_rows
        else np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    )
    return records, feature_matrix, image_ids


def run_preprocessing(
    train_dir: Path = ISIC2016_TRAIN_DIR,
    test_dir: Path = ISIC2016_TEST_DIR,
    output_dir: Path = PROCESSED_DIR,
    target_size: tuple[int, int] = TARGET_IMAGE_SIZE,
    label_csv: Path | None = None,
) -> dict[str, int]:
    """Run deterministic preprocessing for both training and test folders."""
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_map = load_optional_labels(label_csv)

    train_records, X_train, train_ids = process_split(
        "train", train_dir, output_dir, target_size, labels_map
    )
    test_records, X_test, test_ids = process_split(
        "test", test_dir, output_dir, target_size, labels_map
    )

    all_records = train_records + test_records
    manifest_path = output_dir / "manifest.csv"
    fieldnames = [
        "image_id",
        "split",
        "source_path",
        "processed_path",
        "orig_width",
        "orig_height",
        "target_width",
        "target_height",
        "label",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    np.savez_compressed(
        output_dir / "features.npz",
        X_train=X_train,
        train_ids=np.asarray(train_ids),
        X_test=X_test,
        test_ids=np.asarray(test_ids),
        feature_names=np.asarray(FEATURE_NAMES),
    )

    labeled_count = sum(1 for r in all_records if r["label"])
    return {
        "train_processed": len(train_records),
        "test_processed": len(test_records),
        "total_processed": len(all_records),
        "feature_dim": len(FEATURE_NAMES),
        "labeled_count": labeled_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ISBI 2016 skin lesion images.")
    parser.add_argument("--train-dir", type=Path, default=ISIC2016_TRAIN_DIR)
    parser.add_argument("--test-dir", type=Path, default=ISIC2016_TEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--label-csv", type=Path, default=None)
    args = parser.parse_args()

    stats = run_preprocessing(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        label_csv=args.label_csv,
    )
    print("Preprocessing complete:", stats)


if __name__ == "__main__":
    main()
