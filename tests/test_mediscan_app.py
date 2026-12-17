"""Comprehensive unit and integration tests for MediScan AI."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter
from sklearn.datasets import load_sample_images

from app import ReportStore, create_app
from src.config import ISIC2016_TEST_DIR, MODELS_DIR
from src.inference_service import (
    INVALID_SKIN_IMAGE_MESSAGE,
    OTHER_SKIN_CONDITION_MESSAGE,
    UNCERTAIN_PREDICTION_MESSAGE,
    LesionAnalyzerService,
    validate_and_open_jpeg,
)
from src.pdf_report import generate_analysis_pdf
from src.verify_dataset import run_verification
from training.model import build_mobilenetv2_binary, load_trained_checkpoint
from training.preprocess import prepare_splits, preprocess_pil_image


def make_textured_jpeg_bytes(size: tuple[int, int] = (224, 224)) -> bytes:
    """Create a sharp, textured in-memory JPEG image for isolated synthetic tests."""
    rng = np.random.default_rng(42)
    arr = rng.integers(80, 200, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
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
            real_lesion_path = ISIC2016_TEST_DIR / "ISIC_0000003.jpg"

            if ckpt_path.exists() and real_lesion_path.exists():
                analyzer = LesionAnalyzerService(model_path=ckpt_path)
                sample_bytes = real_lesion_path.read_bytes()
                sample_name = "ISIC_0000003.jpg"
            else:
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
                analyzer = LesionAnalyzerService(
                    model_path=ckpt_path,
                    domain_gate_path=None,
                    confidence_threshold=0.0,
                )
                sample_bytes = make_textured_jpeg_bytes()
                sample_name = "sample_lesion.jpg"

            loaded_model, ckpt = load_trained_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(ckpt["architecture"], "mobilenet_v2")
            self.assertFalse(loaded_model.training)

            store = ReportStore(cache_dir=tmp_path / "report_cache")
            client = TestClient(create_app(analyzer=analyzer, report_store=store))

            home_res = client.get("/")
            self.assertEqual(home_res.status_code, 200)
            self.assertIn("MediScan AI", home_res.text)
            self.assertEqual(client.get("/static/styles.css").status_code, 200)
            self.assertEqual(client.get("/static/app.js").status_code, 200)

            health_res = client.get("/health")
            self.assertEqual(health_res.status_code, 200)
            self.assertEqual(health_res.json()["status"], "ok")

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

            analyze_res = client.post(
                "/api/analyze",
                files={"file": (sample_name, sample_bytes, "image/jpeg")},
            )
            self.assertEqual(analyze_res.status_code, 200)
            payload = analyze_res.json()
            self.assertEqual(payload["status"], "ok")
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
            self.assertIsInstance(store._meta_cache[payload["report_id"]], dict)

    def test_domain_rejection_blur_and_confidence_gating(self) -> None:
        ckpt_path = MODELS_DIR / "best_model.pth"
        gate_path = MODELS_DIR / "domain_gate.pt"
        lesion_path = ISIC2016_TEST_DIR / "ISIC_0000003.jpg"
        borderline_path = ISIC2016_TEST_DIR / "ISIC_0000015.jpg"
        if not (ckpt_path.exists() and gate_path.exists() and lesion_path.exists()):
            self.skipTest("Trained checkpoint, domain gate, or ISIC test images unavailable.")

        with tempfile.TemporaryDirectory() as tmp:
            store = ReportStore(cache_dir=Path(tmp))
            with TestClient(create_app(report_store=store)) as client:
                # Non-skin building/plant sample images from sklearn
                for sample_file in load_sample_images().filenames:
                    with open(sample_file, "rb") as fh:
                        res = client.post(
                            "/api/analyze",
                            files={"file": (Path(sample_file).name, fh, "image/jpeg")},
                        )
                    self.assertEqual(res.status_code, 400)
                    self.assertEqual(res.json()["detail"], INVALID_SKIN_IMAGE_MESSAGE)

                # Document / screenshot rejection
                doc_img = Image.new("RGB", (640, 480), color=(250, 250, 250))
                draw = ImageDraw.Draw(doc_img)
                draw.rectangle([0, 0, 640, 48], fill=(15, 23, 42))
                draw.text((20, 18), "Document Screenshot Header", fill=(255, 255, 255))
                doc_buf = io.BytesIO()
                doc_img.save(doc_buf, format="JPEG")
                doc_res = client.post(
                    "/api/analyze",
                    files={"file": ("screenshot.jpg", doc_buf.getvalue(), "image/jpeg")},
                )
                self.assertEqual(doc_res.status_code, 400)
                self.assertEqual(doc_res.json()["detail"], INVALID_SKIN_IMAGE_MESSAGE)

                # Blurry lesion -> Uncertain, no forced Benign/Malignant verdict
                with Image.open(lesion_path) as im:
                    blur_buf = io.BytesIO()
                    im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=14)).save(
                        blur_buf, format="JPEG"
                    )
                blur_res = client.post(
                    "/api/analyze",
                    files={"file": ("blurry.jpg", blur_buf.getvalue(), "image/jpeg")},
                )
                self.assertEqual(blur_res.status_code, 200)
                blur_body = blur_res.json()
                self.assertEqual(blur_body["status"], "uncertain")
                self.assertEqual(blur_body["predicted_class"], "Uncertain")
                self.assertEqual(blur_body["message"], UNCERTAIN_PREDICTION_MESSAGE)

                # Low-confidence tie (~50%) -> Uncertain, no forced diagnosis
                tie_analyzer = LesionAnalyzerService(
                    model_path=ckpt_path,
                    domain_gate_path=gate_path,
                    scope_classifier_path=None,
                    confidence_threshold=0.52,
                )
                tie_analyzer.ensure_loaded()
                # Force classifier bias so sigmoid(~0.0) = 0.50 on an isolated copy
                with torch.no_grad():
                    tie_analyzer._model.classifier[1].weight.zero_()
                    tie_analyzer._model.classifier[1].bias.zero_()
                with Image.open(lesion_path) as im:
                    unc_body = tie_analyzer.predict_pil(im.convert("RGB"), "tie_lesion.jpg")
                self.assertEqual(unc_body["status"], "uncertain")
                self.assertEqual(unc_body["predicted_class"], "Uncertain")
                self.assertIsNone(unc_body["benign_probability"])
                self.assertIsNone(unc_body["malignant_probability"])
                self.assertEqual(unc_body["message"], UNCERTAIN_PREDICTION_MESSAGE)

                # Verify scope head blocks Benign/Malignant percentages cleanly when triggered
                out_scope_analyzer = LesionAnalyzerService(
                    model_path=ckpt_path,
                    domain_gate_path=gate_path,
                    scope_classifier_path=None,
                )
                out_scope_analyzer.ensure_loaded()
                # Verify scope head blocks Benign/Malignant percentages cleanly when triggered
                out_scope_analyzer._scope_head = {
                    "coef": torch.zeros((1, 1280), dtype=torch.float32),
                    "intercept": torch.tensor([-5.0], dtype=torch.float32),
                    "threshold": 0.5,
                }
                with Image.open(lesion_path) as im:
                    scope_res = out_scope_analyzer.predict_pil(im.convert("RGB"), "skin_cond.jpg")
                self.assertEqual(scope_res["status"], "out_of_scope")
                self.assertEqual(scope_res["message"], OTHER_SKIN_CONDITION_MESSAGE)
                self.assertIsNone(scope_res["benign_probability"])
                self.assertIsNone(scope_res["malignant_probability"])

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

    def test_app_import_excludes_heavy_training_modules(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
