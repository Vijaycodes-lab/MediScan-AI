"""Cached CPU MobileNetV2 inference service with domain, scope, and reliability gates."""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src.config import MODELS_DIR, TARGET_IMAGE_SIZE
from src.mobilenetv2_arch import (
    load_domain_gate_checkpoint,
    load_inference_checkpoint,
    load_scope_classifier_checkpoint,
)

DEFAULT_MODEL_PATH = Path(
    os.environ.get("MEDISCAN_MODEL_PATH", MODELS_DIR / "best_model.pth")
)
DEFAULT_DOMAIN_GATE_PATH = Path(
    os.environ.get("MEDISCAN_DOMAIN_GATE_PATH", MODELS_DIR / "domain_gate.pt")
)
DEFAULT_SCOPE_CLASSIFIER_PATH = Path(
    os.environ.get("MEDISCAN_SCOPE_MODEL_PATH", MODELS_DIR / "scope_classifier.pt")
)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_IMAGE_SIDE = 48
DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_DOMAIN_COS_THRESHOLD = 0.64
DEFAULT_SCOPE_COS_THRESHOLD = 0.73
DEFAULT_SCOPE_PCA_ERR_THRESHOLD = 0.54
DEFAULT_MIN_SHARPNESS_LAP_VAR = 5.0
DEFAULT_MAX_FLAT_RATIO = 0.88

INVALID_SKIN_IMAGE_MESSAGE = "Image not supported for Benign/Malignant classification."
OTHER_SKIN_CONDITION_MESSAGE = "Other skin condition – not classified by this model."
UNCERTAIN_PREDICTION_MESSAGE = (
    "Unable to classify reliably. Please upload a clearer image."
)

_CPU_THREADS_CONFIGURED = False


class InvalidDomainImageError(ValueError):
    """Raised when an uploaded image fails non-skin/unsupported validation."""


def _configure_cpu_runtime() -> None:
    """Limit PyTorch CPU thread pools to keep memory overhead minimal on small hosts."""
    global _CPU_THREADS_CONFIGURED
    if _CPU_THREADS_CONFIGURED:
        return
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _CPU_THREADS_CONFIGURED = True


def validate_and_open_jpeg(filename: str | None, raw_bytes: bytes) -> Image.Image:
    """Validate uploaded filename and JPEG image bytes in a single decode pass."""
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
            if (img.format or "").upper() != "JPEG":
                raise ValueError(
                    f"Invalid image content: expected JPEG data, got {img.format or 'unknown'}."
                )
            img.load()
            return img.copy() if img.mode == "RGB" else img.convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is corrupted or not a readable JPEG image.") from exc


def compute_image_quality_metrics(image: Image.Image) -> dict[str, float]:
    """Compute sharpness (Laplacian variance) and UI/document flatness on 224x224 RGB."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    resized = (
        rgb.resize(TARGET_IMAGE_SIZE, Image.Resampling.BILINEAR)
        if rgb.size != TARGET_IMAGE_SIZE
        else rgb
    )
    arr = np.asarray(resized, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    lap_var = float(lap.var())
    dx = np.abs(np.diff(gray, axis=1))
    flat_ratio = float((dx < 1.5).mean())
    pixel_std = float(gray.std())

    if resized is not rgb:
        resized.close()

    return {
        "laplacian_var": lap_var,
        "flat_ratio": flat_ratio,
        "pixel_std": pixel_std,
    }


def preprocess_pil_for_inference(
    image: Image.Image,
    image_size: tuple[int, int] = TARGET_IMAGE_SIZE,
    mean: tuple[float, float, float] = DEFAULT_IMAGENET_MEAN,
    std: tuple[float, float, float] = DEFAULT_IMAGENET_STD,
) -> torch.Tensor:
    """Resize to 224x224 RGB and normalize in-place without torchvision overhead."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    if rgb_img.size != image_size:
        resized = rgb_img.resize(image_size, Image.Resampling.BILINEAR)
    else:
        resized = rgb_img

    arr = np.asarray(resized, dtype=np.float32)
    if not arr.flags.writeable:
        arr = arr.copy()
    arr *= 1.0 / 255.0
    arr -= np.asarray(mean, dtype=np.float32)
    arr /= np.asarray(std, dtype=np.float32)

    if resized is not rgb_img:
        resized.close()

    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)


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
    """Singleton-style CPU inference service keeping one model & scope gate in memory."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        domain_gate_path: Path | None = DEFAULT_DOMAIN_GATE_PATH,
        scope_classifier_path: Path | None = DEFAULT_SCOPE_CLASSIFIER_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.domain_gate_path = (
            Path(domain_gate_path) if domain_gate_path is not None else None
        )
        self.scope_classifier_path = (
            Path(scope_classifier_path) if scope_classifier_path is not None else None
        )
        self.confidence_threshold = float(confidence_threshold)
        self._model: torch.nn.Module | None = None
        self._checkpoint: dict[str, Any] = {}
        self._gate_features: torch.nn.Module | None = None
        self._gate_centroids: torch.Tensor | None = None
        self._gate_meta: dict[str, Any] = {}
        self._scope_head: dict[str, Any] | None = None
        self.device = torch.device("cpu")

    def is_loaded(self) -> bool:
        return self._model is not None

    def is_domain_gate_loaded(self) -> bool:
        return self._gate_features is not None and self._gate_centroids is not None

    def is_scope_classifier_loaded(self) -> bool:
        return self._scope_head is not None

    def ensure_loaded(self) -> None:
        if self._model is None:
            _configure_cpu_runtime()
            self._model, self._checkpoint = load_inference_checkpoint(
                self.model_path, device=self.device
            )
        if (
            self._gate_features is None
            and self.domain_gate_path is not None
            and self.domain_gate_path.exists()
        ):
            self._gate_features, self._gate_centroids, self._gate_meta = (
                load_domain_gate_checkpoint(self.domain_gate_path, device=self.device)
            )
        if (
            self._scope_head is None
            and self.scope_classifier_path is not None
            and self.scope_classifier_path.exists()
        ):
            self._scope_head = load_scope_classifier_checkpoint(
                self.scope_classifier_path, device=self.device
            )

    def get_model_info(self) -> dict[str, Any]:
        """Return non-sensitive metadata about the loaded checkpoint."""
        if not self.is_loaded() and self.model_path.exists():
            self.ensure_loaded()
        return {
            "architecture": self._checkpoint.get("architecture", "mobilenet_v2"),
            "dataset": "ISIC 2016 Task 3 (Binary: Benign vs Malignant)",
            "supported_classes": ["Benign", "Malignant"],
            "input_size": "224x224 RGB",
            "best_epoch": self._checkpoint.get("best_epoch"),
            "threshold": float(self._checkpoint.get("threshold", 0.5)),
            "confidence_threshold": self.confidence_threshold,
            "domain_gate_loaded": self.is_domain_gate_loaded(),
            "scope_classifier_loaded": self.is_scope_classifier_loaded(),
            "model_available": self.model_path.exists(),
        }

    def _compute_domain_and_scope_metrics(
        self, tensor: torch.Tensor
    ) -> dict[str, float | None]:
        """Compute embedding similarity, PCA residual, and optional scope probability."""
        if self._gate_features is None or self._gate_centroids is None:
            return {
                "domain_similarity": None,
                "pca_residual": None,
                "scope_supported_prob": None,
            }

        with torch.inference_mode():
            fmap = self._gate_features(tensor)
            emb = torch.nn.functional.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            domain_cos = float(torch.matmul(emb, self._gate_centroids.t()).max().item())

            pca_err: float | None = None
            pca_mean = self._gate_meta.get("pca_mean")
            pca_comps = self._gate_meta.get("pca_components")
            if pca_mean is not None and pca_comps is not None:
                centered = emb[0] - pca_mean
                proj = torch.matmul(centered, pca_comps.t())
                recon = pca_mean + torch.matmul(proj, pca_comps)
                pca_err = float(torch.norm(emb[0] - recon).item())

            scope_prob: float | None = None
            if self._scope_head is not None:
                logit = (
                    torch.matmul(emb, self._scope_head["coef"].t())
                    + self._scope_head["intercept"]
                )
                scope_prob = float(torch.sigmoid(logit).item())

        return {
            "domain_similarity": domain_cos,
            "pca_residual": pca_err,
            "scope_supported_prob": scope_prob,
        }

    def predict_pil(
        self,
        image: Image.Image,
        filename: str = "uploaded_lesion.jpg",
        report_id: str = "",
    ) -> dict[str, Any]:
        """Run domain validation, classification-scope checking, and binary inference."""
        self.ensure_loaded()
        assert self._model is not None

        orig_w, orig_h = image.size
        if min(orig_w, orig_h) < MIN_IMAGE_SIDE:
            raise InvalidDomainImageError(INVALID_SKIN_IMAGE_MESSAGE)

        quality = compute_image_quality_metrics(image)
        max_flat = float(self._gate_meta.get("max_flat_ratio", DEFAULT_MAX_FLAT_RATIO))
        if quality["pixel_std"] < 4.0 or quality["flat_ratio"] > max_flat:
            raise InvalidDomainImageError(INVALID_SKIN_IMAGE_MESSAGE)

        img_size = tuple(self._checkpoint.get("image_size", [224, 224]))
        mean = tuple(self._checkpoint.get("imagenet_mean", DEFAULT_IMAGENET_MEAN))
        std = tuple(self._checkpoint.get("imagenet_std", DEFAULT_IMAGENET_STD))
        threshold = float(self._checkpoint.get("threshold", 0.5))

        tensor = preprocess_pil_for_inference(
            image,
            image_size=(int(img_size[0]), int(img_size[1])),
            mean=(float(mean[0]), float(mean[1]), float(mean[2])),
            std=(float(std[0]), float(std[1]), float(std[2])),
        )

        try:
            gate = self._compute_domain_and_scope_metrics(tensor)
            domain_cos = gate["domain_similarity"]
            pca_err = gate["pca_residual"]
            scope_prob = gate["scope_supported_prob"]

            cos_thresh = float(
                self._gate_meta.get("domain_cos_threshold", DEFAULT_DOMAIN_COS_THRESHOLD)
            )
            if domain_cos is not None and domain_cos < cos_thresh:
                raise InvalidDomainImageError(INVALID_SKIN_IMAGE_MESSAGE)

            analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            model_info = self.get_model_info()
            validation_meta = {
                "domain_similarity": round(domain_cos, 4) if domain_cos is not None else None,
                "pca_residual": round(pca_err, 4) if pca_err is not None else None,
                "scope_supported_prob": round(scope_prob, 4) if scope_prob is not None else None,
                "sharpness_laplacian_var": round(quality["laplacian_var"], 2),
            }

            # Stage 2a: Sharpness check before scope/lesion classification
            min_lap = float(
                self._gate_meta.get("min_sharpness_lap_var", DEFAULT_MIN_SHARPNESS_LAP_VAR)
            )
            if quality["laplacian_var"] < min_lap:
                return {
                    "status": "uncertain",
                    "uncertain_reason": "low_sharpness",
                    "report_id": "",
                    "filename": filename,
                    "analyzed_at": analyzed_at,
                    "image_dimensions": f"{orig_w}x{orig_h}",
                    "predicted_class": "Uncertain",
                    "message": UNCERTAIN_PREDICTION_MESSAGE,
                    "confidence_percent": None,
                    "benign_probability": None,
                    "malignant_probability": None,
                    "disclaimer": (
                        "Educational & Research Prototype Only: This AI output is NOT a medical "
                        "diagnosis. Always consult a board-certified dermatologist."
                    ),
                    "validation": validation_meta,
                    "model_info": model_info,
                }

            # Stage 2b: Classification-scope check (separate from Benign/Malignant confidence)
            scope_cos_thresh = float(
                self._gate_meta.get("scope_cos_threshold", DEFAULT_SCOPE_COS_THRESHOLD)
            )
            scope_pca_thresh = float(
                self._gate_meta.get("scope_pca_err_threshold", DEFAULT_SCOPE_PCA_ERR_THRESHOLD)
            )
            scope_prob_thresh = float(
                self._scope_head.get("threshold", 0.5) if self._scope_head else 0.5
            )
            out_of_scope_by_head = scope_prob is not None and scope_prob < scope_prob_thresh
            out_of_scope_by_manifold = (
                (domain_cos is not None and domain_cos < scope_cos_thresh)
                or (pca_err is not None and pca_err > scope_pca_thresh)
            )

            if out_of_scope_by_head or out_of_scope_by_manifold:
                return {
                    "status": "out_of_scope",
                    "scope_reason": "other_skin_condition_or_non_dermoscopic",
                    "report_id": "",
                    "filename": filename,
                    "analyzed_at": analyzed_at,
                    "image_dimensions": f"{orig_w}x{orig_h}",
                    "predicted_class": "Out of Scope",
                    "message": OTHER_SKIN_CONDITION_MESSAGE,
                    "confidence_percent": None,
                    "benign_probability": None,
                    "malignant_probability": None,
                    "disclaimer": (
                        "Scope Notice: This model is trained only on ISIC 2016 Task 3 dermoscopic "
                        "lesions (Benign vs Malignant) and is not trained on blisters, rashes, "
                        "acne, eczema, or other skin conditions. Consult a qualified dermatologist."
                    ),
                    "validation": validation_meta,
                    "model_info": model_info,
                }

            # Stage 3: Supported 2-class Benign/Malignant inference
            with torch.inference_mode():
                logit = self._model(tensor)
                malignant_prob = float(torch.sigmoid(logit).item())
        finally:
            del tensor

        benign_prob = 1.0 - malignant_prob
        confidence = max(malignant_prob, benign_prob)

        if confidence < self.confidence_threshold:
            return {
                "status": "uncertain",
                "uncertain_reason": "low_confidence",
                "report_id": "",
                "filename": filename,
                "analyzed_at": analyzed_at,
                "image_dimensions": f"{orig_w}x{orig_h}",
                "predicted_class": "Uncertain",
                "message": UNCERTAIN_PREDICTION_MESSAGE,
                "confidence_percent": None,
                "benign_probability": None,
                "malignant_probability": None,
                "disclaimer": (
                    "Educational & Research Prototype Only: Prediction confidence is below the "
                    "reliability threshold. This is NOT a medical diagnosis; consult a dermatologist."
                ),
                "validation": validation_meta,
                "model_info": model_info,
            }

        predicted_class = "Malignant" if malignant_prob >= threshold else "Benign"
        triage = build_triage_guidance(predicted_class, malignant_prob)

        return {
            "status": "ok",
            "report_id": report_id,
            "filename": filename,
            "analyzed_at": analyzed_at,
            "image_dimensions": f"{orig_w}x{orig_h}",
            "predicted_class": predicted_class,
            "confidence_percent": round(confidence * 100.0, 2),
            "benign_probability": round(benign_prob, 4),
            "malignant_probability": round(malignant_prob, 4),
            "risk_level": triage["risk_level"],
            "summary_text": triage["summary_text"],
            "triage_recommendation": triage["triage_recommendation"],
            "disclaimer": triage["disclaimer"],
            "validation": validation_meta,
            "model_info": model_info,
        }
