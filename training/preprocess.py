"""ISIC 2016 Task 3 binary preprocessing, stratified splitting, and PyTorch DataLoaders."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    IMAGE_EXTENSIONS,
    ISIC2016_TEST_CSV_PATH,
    ISIC2016_TEST_DIR,
    ISIC2016_TRAIN_CSV_PATH,
    ISIC2016_TRAIN_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    TARGET_IMAGE_SIZE,
)
from src.verify_dataset import normalize_isic2016_label

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
LABEL_TO_INT = {"benign": 0, "malignant": 1}
INT_TO_LABEL = {0: "Benign", 1: "Malignant"}


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_transforms(is_train: bool, image_size: tuple[int, int] = TARGET_IMAGE_SIZE) -> transforms.Compose:
    """Return image transforms with augmentation applied only for training."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_pil_image(image: Image.Image, image_size: tuple[int, int] = TARGET_IMAGE_SIZE) -> torch.Tensor:
    """Convert a PIL image to RGB, resize to 224x224, normalize, and add batch dim."""
    rgb_img = image.convert("RGB")
    tensor = build_transforms(is_train=False, image_size=image_size)(rgb_img)
    return tensor.unsqueeze(0)


def _index_image_files(folder: Path) -> dict[str, Path]:
    """Recursively map image ID (stem) to file path for JPG/JPEG images."""
    mapping: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
            mapping[path.stem] = path
    return mapping


def _load_isic2016_records(image_dir: Path, csv_path: Path) -> pd.DataFrame:
    """Match ISIC 2016 image files with binary labels from a ground-truth CSV."""
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")

    id_to_path = _index_image_files(image_dir)
    records: list[dict[str, object]] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r]

    first = rows[0] if rows else []
    has_header = bool(first and first[0].strip().lower() in {"image", "image_id", "id"})
    data_rows = rows[1:] if has_header else rows

    for row in data_rows:
        img_id = row[0].strip()
        label_str = normalize_isic2016_label(row[1])
        img_path = id_to_path.get(img_id)
        if img_path is None:
            raise FileNotFoundError(f"Missing image file for ID {img_id} in {image_dir}")
        records.append(
            {
                "image_id": img_id,
                "image_path": str(img_path),
                "label_name": label_str,
                "label": LABEL_TO_INT[label_str],
            }
        )
    return pd.DataFrame(records)


def prepare_splits(
    train_dir: Path = ISIC2016_TRAIN_DIR,
    train_csv: Path = ISIC2016_TRAIN_CSV_PATH,
    test_dir: Path = ISIC2016_TEST_DIR,
    test_csv: Path = ISIC2016_TEST_CSV_PATH,
    splits_dir: Path = SPLITS_DIR,
    val_ratio: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/val splits (no leakage) and load held-out test split."""
    full_train_df = _load_isic2016_records(train_dir, train_csv)
    train_df, val_df = train_test_split(
        full_train_df,
        test_size=val_ratio,
        stratify=full_train_df["label"],
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = _load_isic2016_records(test_dir, test_csv)

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
    return train_df, val_df, test_df


class ISIC2016BinaryDataset(Dataset):
    """Lazy-loading PyTorch Dataset for ISIC 2016 binary lesion images."""

    def __init__(self, df: pd.DataFrame, transform: Callable | None = None) -> None:
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.image_ids = df["image_id"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb) if self.transform else transforms.ToTensor()(rgb)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return tensor, label, self.image_ids[idx]


def compute_pos_weight(train_df: pd.DataFrame) -> float:
    """Compute positive class (malignant=1) weight from training split only."""
    pos_count = int((train_df["label"] == 1).sum())
    neg_count = int((train_df["label"] == 0).sum())
    if pos_count == 0:
        raise ValueError("Training split contains 0 malignant samples.")
    return float(neg_count / pos_count)


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    image_size: tuple[int, int] = TARGET_IMAGE_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create batch DataLoaders for train, validation, and test splits."""
    train_ds = ISIC2016BinaryDataset(train_df, transform=build_transforms(True, image_size))
    val_ds = ISIC2016BinaryDataset(val_df, transform=build_transforms(False, image_size))
    test_ds = ISIC2016BinaryDataset(test_df, transform=build_transforms(False, image_size))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    tr, va, te = prepare_splits()
    print(
        {
            "train_count": len(tr),
            "train_malignant": int((tr["label"] == 1).sum()),
            "val_count": len(va),
            "val_malignant": int((va["label"] == 1).sum()),
            "test_count": len(te),
            "test_malignant": int((te["label"] == 1).sum()),
            "train_pos_weight": round(compute_pos_weight(tr), 4),
        }
    )
