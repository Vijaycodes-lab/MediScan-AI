"""Unit and smoke tests for the MediscanAI pipeline."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.config import TARGET_IMAGE_SIZE
from src.predict import predict_images
from src.preprocess import (
    FEATURE_NAMES,
    extract_image_features,
    letterbox_rgb,
    run_preprocessing,
)
from src.train import train_supervised
from src.verify_dataset import run_verification


class TestMediscanPipeline(unittest.TestCase):
    def test_dataset_verification_reflects_current_files(self) -> None:
        summary = run_verification(save_outputs=False)
        self.assertEqual(summary["isic2016_train_images"]["verified_images"], 900)
        self.assertEqual(summary["isic2016_test_images"]["verified_images"], 379)
        self.assertEqual(summary["isic2016_train_csv"]["record_count"], 900)
        self.assertEqual(summary["isic2016_test_csv"]["record_count"], 379)
        self.assertEqual(summary["alignment"]["train_matched"], 900)
        self.assertEqual(summary["alignment"]["test_matched"], 379)
        self.assertTrue(summary["alignment"]["ready_for_supervised_training"])

    def test_letterbox_and_features(self) -> None:
        img = np.random.randint(0, 255, size=(120, 240, 3), dtype=np.uint8)
        boxed = letterbox_rgb(img, TARGET_IMAGE_SIZE)
        self.assertEqual(boxed.shape, (224, 224, 3))
        self.assertEqual(boxed.dtype, np.uint8)

        feats = extract_image_features(boxed, orig_w=240, orig_h=120)
        self.assertEqual(feats.shape, (len(FEATURE_NAMES),))
        self.assertEqual(feats.dtype, np.float32)
        self.assertFalse(np.isnan(feats).any())

    def test_end_to_end_pipeline_in_tempdir(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_dir = tmp_path / "train"
            test_dir = tmp_path / "test"
            proc_dir = tmp_path / "processed"
            models_dir = tmp_path / "models"
            reports_dir = tmp_path / "reports"
            train_dir.mkdir()
            test_dir.mkdir()

            csv_path = tmp_path / "labels.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["image", "benign", "malignant"])
                for idx in range(12):
                    img_id = f"SYN_{idx:04d}"
                    label_is_mal = idx % 2
                    base_val = 200 if label_is_mal else 60
                    patch = np.clip(
                        rng.normal(base_val, 20, size=(80, 100, 3)), 0, 255
                    ).astype(np.uint8)
                    cv2.imwrite(str(train_dir / f"{img_id}.jpg"), patch)
                    writer.writerow([img_id, 1 - label_is_mal, label_is_mal])

            test_patch = rng.integers(0, 255, size=(90, 90, 3), dtype=np.uint8)
            cv2.imwrite(str(test_dir / "SYN_TEST_0001.jpg"), test_patch)

            stats = run_preprocessing(
                train_dir=train_dir,
                test_dir=test_dir,
                output_dir=proc_dir,
                label_csv=csv_path,
            )
            self.assertEqual(stats["train_processed"], 12)
            self.assertEqual(stats["test_processed"], 1)
            self.assertEqual(stats["labeled_count"], 12)

            metrics = train_supervised(
                features_path=proc_dir / "features.npz",
                manifest_path=proc_dir / "manifest.csv",
                models_dir=models_dir,
                reports_dir=reports_dir,
                n_splits=3,
            )
            self.assertIn(
                metrics["best_model"],
                {"logistic_regression_balanced", "random_forest_balanced"},
            )
            self.assertTrue((models_dir / "classifier.pkl").exists())

            preds = predict_images(
                test_dir / "SYN_TEST_0001.jpg",
                model_path=models_dir / "classifier.pkl",
            )
            self.assertEqual(len(preds), 1)
            self.assertIn(preds[0]["predicted_class"], {"benign", "malignant"})
            self.assertAlmostEqual(
                sum(preds[0]["probabilities"].values()), 1.0, places=3
            )

    def test_train_blocks_without_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_dir = tmp_path / "train"
            test_dir = tmp_path / "test"
            proc_dir = tmp_path / "processed"
            train_dir.mkdir()
            test_dir.mkdir()

            img = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(train_dir / "UNLABELED_1.jpg"), img)
            run_preprocessing(train_dir=train_dir, test_dir=test_dir, output_dir=proc_dir)

            with self.assertRaises(ValueError):
                train_supervised(
                    features_path=proc_dir / "features.npz",
                    manifest_path=proc_dir / "manifest.csv",
                    models_dir=tmp_path / "models",
                    reports_dir=tmp_path / "reports",
                )


if __name__ == "__main__":
    unittest.main()
