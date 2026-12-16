"""Read-only dataset verification and exploratory summary for MediscanAI."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import (
    DATASET_DIR,
    IMAGE_EXTENSIONS,
    ISIC2016_TEST_CSV_PATH,
    ISIC2016_TEST_DIR,
    ISIC2016_TRAIN_CSV_PATH,
    ISIC2016_TRAIN_DIR,
    ISIC2018_CLASSES,
    ISIC2018_CSV_PATH,
    REPORTS_DIR,
)


def inspect_image_folder(folder: Path) -> dict[str, Any]:
    """Inspect all image files recursively in a folder without modifying them."""
    if not folder.exists():
        return {
            "exists": False,
            "path": str(folder),
            "total_files": 0,
            "verified_images": 0,
            "corrupted_images": [],
            "duplicate_stems": [],
            "formats": {},
            "modes": {},
            "width_range": None,
            "height_range": None,
            "top_dimensions": [],
            "image_ids": set(),
        }

    files = sorted(p for p in folder.rglob("*") if p.is_file())
    stems: list[str] = []
    corrupted: list[dict[str, str]] = []
    formats: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    dims: Counter[tuple[int, int]] = Counter()
    unsupported: list[str] = []

    for path in files:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            unsupported.append(path.name)
            continue
        stems.append(path.stem)
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                formats[str(img.format)] += 1
                modes[str(img.mode)] += 1
                dims[img.size] += 1
        except Exception as exc:  # noqa: BLE001
            corrupted.append({"file": path.name, "error": str(exc)})

    stem_counts = Counter(stems)
    dup_stems = sorted(k for k, v in stem_counts.items() if v > 1)
    widths = [w for w, _ in dims]
    heights = [h for _, h in dims]

    return {
        "exists": True,
        "path": str(folder),
        "total_files": len(files),
        "verified_images": sum(formats.values()),
        "unsupported_files": unsupported,
        "corrupted_images": corrupted,
        "duplicate_stems": dup_stems,
        "formats": dict(formats),
        "modes": dict(modes),
        "width_range": [min(widths), max(widths)] if widths else None,
        "height_range": [min(heights), max(heights)] if heights else None,
        "unique_dimension_count": len(dims),
        "top_dimensions": [
            {"width": w, "height": h, "count": c}
            for (w, h), c in dims.most_common(10)
        ],
        "image_ids": set(stems),
    }


def normalize_isic2016_label(raw_value: str) -> str:
    """Normalize ISIC 2016 Task 3 label strings/numerics to 'benign' or 'malignant'."""
    val = raw_value.strip().lower()
    if val in {"benign", "0", "0.0"}:
        return "benign"
    if val in {"malignant", "1", "1.0"}:
        return "malignant"
    raise ValueError(f"Unrecognized ISIC 2016 label value: {raw_value!r}")


def inspect_isic2016_csv(csv_path: Path) -> dict[str, Any]:
    """Inspect a headerless 2-column ISIC 2016 Task 3 ground-truth CSV."""
    if not csv_path.exists():
        return {"exists": False, "path": str(csv_path), "record_count": 0, "image_ids": set()}

    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = [row for row in csv.reader(fh) if row]

    first_row = rows[0] if rows else []
    has_header = bool(
        first_row
        and first_row[0].strip().lower() in {"image", "image_id", "id"}
    )
    data_rows = rows[1:] if has_header else rows

    ids: list[str] = []
    raw_values: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    invalid_rows: list[list[str]] = []

    for row in data_rows:
        if len(row) < 2:
            invalid_rows.append(row)
            continue
        img_id = row[0].strip()
        raw_lbl = row[1].strip()
        try:
            norm_lbl = normalize_isic2016_label(raw_lbl)
        except ValueError:
            invalid_rows.append(row)
            continue
        ids.append(img_id)
        raw_values[raw_lbl] += 1
        class_counts[norm_lbl] += 1

    id_counts = Counter(ids)
    duplicates = sorted(k for k, v in id_counts.items() if v > 1)

    return {
        "exists": True,
        "path": str(csv_path),
        "has_header": has_header,
        "header_or_first_row": first_row,
        "column_count": len(first_row),
        "record_count": len(data_rows),
        "unique_id_count": len(id_counts),
        "duplicate_ids": duplicates,
        "invalid_rows": invalid_rows,
        "raw_label_values": dict(raw_values),
        "class_distribution": {
            "benign": int(class_counts.get("benign", 0)),
            "malignant": int(class_counts.get("malignant", 0)),
        },
        "image_ids": set(ids),
    }


def inspect_isic2018_csv(csv_path: Path) -> dict[str, Any]:
    """Inspect the ISIC 2018 Task 3 ground-truth CSV (reference only, unused for ISIC 2016)."""
    if not csv_path.exists():
        return {"exists": False, "path": str(csv_path), "record_count": 0}

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    ids = [r["image"] for r in rows]
    id_counts = Counter(ids)
    duplicates = sorted(k for k, v in id_counts.items() if v > 1)
    class_cols = [c for c in columns if c != "image"]
    class_counts = {c: 0 for c in class_cols}
    non_single_label = 0

    for row in rows:
        active = [c for c in class_cols if float(row[c]) == 1.0]
        if len(active) != 1:
            non_single_label += 1
        for c in active:
            class_counts[c] += 1

    return {
        "exists": True,
        "path": str(csv_path),
        "columns": columns,
        "record_count": len(rows),
        "unique_id_count": len(id_counts),
        "duplicate_ids": duplicates,
        "non_single_label_rows": non_single_label,
        "class_distribution": class_counts,
        "image_ids": set(ids),
    }


def save_class_distribution_plot(
    train_counts: dict[str, int],
    test_counts: dict[str, int],
    output_path: Path,
) -> None:
    """Save a bar chart of ISIC 2016 Task 3 binary class distribution."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["benign", "malignant"]
    train_vals = [train_counts.get(k, 0) for k in labels]
    test_vals = [test_counts.get(k, 0) for k in labels]
    x = [0, 1]
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    b1 = ax.bar([i - width / 2 for i in x], train_vals, width, label="Train (900)", color="#2563eb")
    b2 = ax.bar([i + width / 2 for i in x], test_vals, width, label="Test (379)", color="#0ea5e9")
    ax.set_xticks(x)
    ax.set_xticklabels(["Benign", "Malignant"])
    ax.set_title("ISIC 2016 Task 3 Binary Class Distribution")
    ax.set_ylabel("Image Count")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_verification(save_outputs: bool = True) -> dict[str, Any]:
    """Run full read-only ISIC 2016 Task 3 dataset verification and return summary dict."""
    train_info = inspect_image_folder(ISIC2016_TRAIN_DIR)
    test_info = inspect_image_folder(ISIC2016_TEST_DIR)
    train_csv_info = inspect_isic2016_csv(ISIC2016_TRAIN_CSV_PATH)
    test_csv_info = inspect_isic2016_csv(ISIC2016_TEST_CSV_PATH)
    isic2018_info = inspect_isic2018_csv(ISIC2018_CSV_PATH)

    train_img_ids: set[str] = train_info.pop("image_ids")
    test_img_ids: set[str] = test_info.pop("image_ids")
    train_csv_ids: set[str] = train_csv_info.pop("image_ids")
    test_csv_ids: set[str] = test_csv_info.pop("image_ids")
    isic2018_info.pop("image_ids", None)

    missing_train_imgs = sorted(train_csv_ids - train_img_ids)
    unlabeled_train_imgs = sorted(train_img_ids - train_csv_ids)
    missing_test_imgs = sorted(test_csv_ids - test_img_ids)
    unlabeled_test_imgs = sorted(test_img_ids - test_csv_ids)

    ready = (
        train_info["verified_images"] > 0
        and train_csv_info["exists"]
        and len(missing_train_imgs) == 0
        and len(unlabeled_train_imgs) == 0
        and len(train_info["corrupted_images"]) == 0
        and len(train_csv_info["duplicate_ids"]) == 0
        and len(train_csv_info["invalid_rows"]) == 0
    )

    summary = {
        "dataset_dir": str(DATASET_DIR),
        "task": "ISIC 2016 Task 3 Binary Classification (Benign vs Malignant)",
        "isic2016_train_images": train_info,
        "isic2016_test_images": test_info,
        "isic2016_train_csv": train_csv_info,
        "isic2016_test_csv": test_csv_info,
        "alignment": {
            "train_matched": len(train_img_ids & train_csv_ids),
            "train_missing_images": missing_train_imgs,
            "train_unlabeled_images": unlabeled_train_imgs,
            "test_matched": len(test_img_ids & test_csv_ids),
            "test_missing_images": missing_test_imgs,
            "test_unlabeled_images": unlabeled_test_imgs,
            "train_test_image_overlap": len(train_img_ids & test_img_ids),
            "ready_for_supervised_training": ready,
        },
        "unused_reference_files": {
            "isic2018_csv_excluded_per_rules": isic2018_info["path"] if isic2018_info.get("exists") else None,
        },
    }

    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if train_csv_info.get("exists"):
            save_class_distribution_plot(
                train_csv_info["class_distribution"],
                test_csv_info.get("class_distribution", {}),
                REPORTS_DIR / "isic2016_class_distribution.png",
            )

    return summary


if __name__ == "__main__":
    result = run_verification(save_outputs=True)
    print(json.dumps(result, indent=2))
