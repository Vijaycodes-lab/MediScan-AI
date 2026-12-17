"""Comprehensive unit and integration tests for MediScan AI."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import ReportStore, create_app
from src.config import MODELS_DIR
from src.inference_service import LesionAnalyzerService, validate_and_open_jpeg
from src.pdf_report import generate_analysis_pdf
from src.verify_dataset import run_verification
from training.model import build_mobilenetv2_binary, load_trained_checkpoint
from training.preprocess import prepare_splits, preprocess_pil_image


def make_jpeg_bytes(color: tuple[int, int, int] = (180, 110, 95), size: tuple[int, int] = (128, 128)) -> bytes:
    """Create an in-memory valid JPEG image."""
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestMediScanAI(unittest.TestCase):
    def test_isic2016_dataset_verification(self) -> None:
        summary = run_verification(save_outputs=False)
        self.assertEqual(summary["isic2016_train_images"]["verified_images"], 900)
        self.assertEqual(summary["isic2016_test_images"]["verified_images"], 379)
        self.assertEqual(summary["isic2016_train_csv"]["record_count"], 900)
        self.assertEqual(summary["isic2016_test_csv"]["record_count"], 379)
        self.assertEqual(summary["alignment"]["train_matched"], 900)
        self.assertEqual(summary["alignment"]["test_matched"], 379)
        self.assertTrue(summary["alignment"]["ready_for_supervised_training"])

    def test_splits_have_no_leakage_and_preprocess_tensor_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            train_df, val_df, test_df = prepare_splits(splits_dir=Path(tmp))
            self.assertEqual(len(train_df), 720)
            self.assertEqual(len(val_df), 180)
            self.assertEqual(len(test_df), 379)
            self.assertEqual(len(set(train_df["image_id"]) & set(val_df["image_id"])), 0)
            self.assertEqual(len(set(train_df["image_id"]) & set(test_df["image_id"])), 0)

        img = Image.new("RGB", (320, 240), color=(120, 80, 70))
        tensor = preprocess_pil_image(img)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_invalid_image_validation(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_open_jpeg("lesion.png", b"not jpeg")
        with self.assertRaises(ValueError):
            validate_and_open_jpeg("lesion.jpg", b"")
        with self.assertRaises(ValueError):
            validate_and_open_jpeg("corrupt.jpg", b"not-real-jpeg-bytes")

        png_buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(100, 100, 100)).save(png_buf, format="PNG")
        with self.assertRaises(ValueError):
            validate_and_open_jpeg("spoofed.jpg", png_buf.getvalue())

    def test_model_checkpoint_and_api_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_path = MODELS_DIR / "best_model.pth"
            if not ckpt_path.exists():
                ckpt_path = tmp_path / "temp_best_model.pth"
                model = build_mobilenetv2_binary(pretrained=False, freeze_until_block=0)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "architecture": "mobilenet_v2",
                        "image_size": [224, 224],
                        "class_names": ["Benign", "Malignant"],
                        "threshold": 0.5,
                        "best_epoch": 1,
                    },
                    ckpt_path,
                )

            loaded_model, ckpt = load_trained_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(ckpt["architecture"], "mobilenet_v2")
            self.assertFalse(loaded_model.training)

            analyzer = LesionAnalyzerService(model_path=ckpt_path)
            store = ReportStore(cache_dir=tmp_path / "report_cache")
            client = TestClient(create_app(analyzer=analyzer, report_store=store))

            # Frontend & static assets
            home_res = client.get("/")
            self.assertEqual(home_res.status_code, 200)
            self.assertIn("MediScan AI", home_res.text)
            self.assertEqual(client.get("/static/styles.css").status_code, 200)
            self.assertEqual(client.get("/static/app.js").status_code, 200)

            # Health endpoint
            health_res = client.get("/health")
            self.assertEqual(health_res.status_code, 200)
            self.assertEqual(health_res.json()["status"], "ok")

            # Invalid uploads rejected cleanly
            bad_ext = client.post(
                "/api/analyze",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(bad_ext.status_code, 400)

            bad_jpg = client.post(
                "/api/analyze",
                files={"file": ("broken.jpg", b"corrupted", "image/jpeg")},
            )
            self.assertEqual(bad_jpg.status_code, 400)

            # Valid JPEG upload -> analyze -> download PDF
            jpg_bytes = make_jpeg_bytes()
            analyze_res = client.post(
                "/api/analyze",
                files={"file": ("sample_lesion.jpg", jpg_bytes, "image/jpeg")},
            )
            self.assertEqual(analyze_res.status_code, 200)
            payload = analyze_res.json()
            self.assertIn(payload["predicted_class"], {"Benign", "Malignant"})
            self.assertAlmostEqual(
                payload["benign_probability"] + payload["malignant_probability"],
                1.0,
                places=3,
            )
            self.assertIn("not a medical diagnosis", payload["disclaimer"].lower())

            pdf_res = client.get(f"/api/report/{payload['report_id']}/pdf")
            self.assertEqual(pdf_res.status_code, 200)
            self.assertEqual(pdf_res.headers["content-type"], "application/pdf")
            self.assertTrue(pdf_res.content.startswith(b"%PDF-"))

            missing_pdf = client.get("/api/report/doesnotexist/pdf")
            self.assertEqual(missing_pdf.status_code, 404)

            # Verify ReportStore caches metadata dict only (no PIL Image kept in RAM)
            self.assertIsInstance(store._meta_cache[payload["report_id"]], dict)

    def test_app_import_excludes_heavy_training_modules(self) -> None:
        import subprocess
        import sys

        code = (
            "import sys, app; "
            "bad = [m for m in ('torchvision','pandas','sklearn','scipy','cv2','matplotlib','training') if m in sys.modules]; "
            "assert not bad, f'Unexpected heavy modules loaded: {bad}'; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("OK", proc.stdout)

    def test_pdf_generator_direct(self) -> None:
        img = Image.new("RGB", (180, 180), color=(140, 90, 80))
        pdf_bytes = generate_analysis_pdf(
            img,
            {
                "report_id": "abc123",
                "filename": "lesion.jpg",
                "predicted_class": "Benign",
                "confidence_percent": 82.5,
                "benign_probability": 0.825,
                "malignant_probability": 0.175,
                "summary_text": "Educational test summary.",
                "triage_recommendation": "Consult a dermatologist if changing.",
                "model_info": {"architecture": "mobilenet_v2", "dataset": "ISIC 2016 Task 3"},
            },
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 1000)


if __name__ == "__main__":
    unittest.main()
