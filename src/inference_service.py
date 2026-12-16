"""Cached MobileNetV2 inference service and triage guidance formatting."""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

from src.config import MODELS_DIR
from training.model import load_trained_checkpoint
from training.preprocess import preprocess_pil_image

DEFAULT_MODEL_PATH = Path(os.environ.get("MEDISCAN_MODEL_PATH", MODELS_DIR / "best_model.pth"))
ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


def validate_and_open_jpeg(filename: str | None, raw_bytes: bytes) -> Image.Image:
    """Validate uploaded filename and JPEG image bytes safely."""
    if not filename:
        raise ValueError("No filename was provided.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file format. Please upload a JPG or JPEG image.")
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds maximum allowed size of 15 MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if (img.format or "").upper() != "JPEG":
                raise ValueError(
                    f"Invalid image content: expected JPEG data, got {img.format or 'unknown'}."
                )
            return img.convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is corrupted or not a readable JPEG image.") from exc


def build_triage_guidance(predicted_class: str, malignant_prob: float) -> dict[str, str]:
    """Generate plain-language summary, triage recommendation, and medical disclaimer."""
    disclaimer = (
        "Educational & Research Prototype Only: This AI output is NOT a medical diagnosis. "
        "Do not start, stop, or change any medication or treatment based solely on AI predictions. "
        "Always consult a board-certified dermatologist or qualified physician."
    )

    if predicted_class == "Malignant":
        return {
            "risk_level": "High Attention — Dermatologist Evaluation Recommended",
            "summary_text": (
                f"The model identified visual features associated with a potentially malignant lesion "
                f"(estimated malignant probability: {malignant_prob * 100:.1f}%)."
            ),
            "triage_recommendation": (
                "Recommended Next Step: Schedule a prompt in-person clinical evaluation with a "
                "qualified dermatologist for dermoscopic examination and clinical assessment, "
                "especially if the lesion is changing in size, shape, color, or bleeding."
            ),
            "disclaimer": disclaimer,
        }

    if malignant_prob >= 0.30:
        return {
            "risk_level": "Moderate Caution — Clinical Monitoring Advised",
            "summary_text": (
                f"The model classified this lesion as Benign, though with borderline probability "
                f"(malignant score: {malignant_prob * 100:.1f}%)."
            ),
            "triage_recommendation": (
                "Recommended Next Step: Have a dermatologist examine the lesion if it is new, "
                "symptomatic, asymmetric, or changing over time."
            ),
            "disclaimer": disclaimer,
        }

    return {
        "risk_level": "Low AI Risk Signal — Routine Monitoring",
        "summary_text": (
            f"The model classified this lesion as Benign "
            f"(estimated benign confidence: {(1.0 - malignant_prob) * 100:.1f}%)."
        ),
        "triage_recommendation": (
            "Recommended Next Step: Continue routine skin self-checks using the ABCDE criteria "
            "and consult a dermatologist if any changes or symptoms appear."
        ),
        "disclaimer": disclaimer,
    }


class LesionAnalyzerService:
    """Singleton-style inference service keeping MobileNetV2 loaded in memory."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._model: torch.nn.Module | None = None
        self._checkpoint: dict[str, Any] = {}
        self.device = torch.device("cpu")

    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        if self._model is None:
            self._model, self._checkpoint = load_trained_checkpoint(
                self.model_path, device=self.device
            )

    def get_model_info(self) -> dict[str, Any]:
        """Return non-sensitive metadata about the loaded checkpoint."""
        if not self.is_loaded() and self.model_path.exists():
            self.ensure_loaded()
        return {
            "architecture": self._checkpoint.get("architecture", "mobilenet_v2"),
            "dataset": "ISIC 2016 Task 3 (Binary: Benign vs Malignant)",
            "input_size": "224x224 RGB",
            "best_epoch": self._checkpoint.get("best_epoch"),
            "threshold": float(self._checkpoint.get("threshold", 0.5)),
            "model_available": self.model_path.exists(),
        }

    def predict_pil(
        self,
        image: Image.Image,
        filename: str = "uploaded_lesion.jpg",
        report_id: str = "",
    ) -> dict[str, Any]:
        """Preprocess a validated PIL image and return structured prediction & triage."""
        self.ensure_loaded()
        assert self._model is not None

        img_size = tuple(self._checkpoint.get("image_size", [224, 224]))
        threshold = float(self._checkpoint.get("threshold", 0.5))

        tensor = preprocess_pil_image(image, image_size=(int(img_size[0]), int(img_size[1])))
        with torch.inference_mode():
            logit = self._model(tensor.to(self.device))
            malignant_prob = float(torch.sigmoid(logit).item())

        benign_prob = 1.0 - malignant_prob
        predicted_class = "Malignant" if malignant_prob >= threshold else "Benign"
        confidence = malignant_prob if predicted_class == "Malignant" else benign_prob
        triage = build_triage_guidance(predicted_class, malignant_prob)

        return {
            "report_id": report_id,
            "filename": filename,
            "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_dimensions": f"{image.width}x{image.height}",
            "predicted_class": predicted_class,
            "confidence_percent": round(confidence * 100.0, 2),
            "benign_probability": round(benign_prob, 4),
            "malignant_probability": round(malignant_prob, 4),
            "risk_level": triage["risk_level"],
            "summary_text": triage["summary_text"],
            "triage_recommendation": triage["triage_recommendation"],
            "disclaimer": triage["disclaimer"],
            "model_info": self.get_model_info(),
        }
