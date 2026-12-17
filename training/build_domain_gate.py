"""Build the lightweight ~4.8 MB ImageNet MobileNetV2 domain & scope gate artifact."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from src.inference_service import compute_image_quality_metrics, preprocess_pil_for_inference
from training.preprocess import SPLITS_DIR


def build_domain_gate(
    splits_dir: Path = SPLITS_DIR,
    output_path: Path = MODELS_DIR / "domain_gate.pt",
    n_clusters: int = 16,
    pca_components: int = 32,
) -> dict[str, object]:
    """Save fp16 ImageNet features, ISIC 2016 centroids, and PCA subspace."""
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    model = mobilenet_v2(weights=weights).eval()

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    def extract_embedding(path: str) -> tuple[np.ndarray, float, float]:
        with Image.open(path) as im:
            im.draft("RGB", (320, 320))
            rgb = im.convert("RGB")
            q = compute_image_quality_metrics(rgb)
            tensor = preprocess_pil_for_inference(rgb)
        with torch.inference_mode():
            feat_map = model.features(tensor)
            emb = torch.nn.functional.adaptive_avg_pool2d(feat_map, (1, 1)).flatten(1)
        vec = emb[0].numpy().astype(np.float32)
        vec /= float(np.linalg.norm(vec) + 1e-8)
        return vec, q["laplacian_var"], q["flat_ratio"]

    tr_vecs = np.vstack([extract_embedding(p)[0] for p in train_df["image_path"]])
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_SEED).fit(tr_vecs)
    centroids = km.cluster_centers_.astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8

    pca = PCA(n_components=pca_components, random_state=RANDOM_SEED).fit(tr_vecs)
    pca_mean = pca.mean_.astype(np.float32)
    pca_comps = pca.components_.astype(np.float32)

    def eval_split(df: pd.DataFrame) -> dict[str, float]:
        sims, errs, laps, flats = [], [], [], []
        for p in df["image_path"]:
            v, lap, flat = extract_embedding(p)
            sims.append(float((centroids @ v).max()))
            centered = v - pca_mean
            recon = pca_mean + (centered @ pca_comps.T) @ pca_comps
            errs.append(float(np.linalg.norm(v - recon)))
            laps.append(lap)
            flats.append(flat)
        return {
            "count": len(df),
            "cos_min": round(float(min(sims)), 4),
            "cos_p1": round(float(np.percentile(sims, 1)), 4),
            "cos_p5": round(float(np.percentile(sims, 5)), 4),
            "cos_median": round(float(np.median(sims)), 4),
            "pca_err_p95": round(float(np.percentile(errs, 95)), 4),
            "pca_err_p99": round(float(np.percentile(errs, 99)), 4),
            "pca_err_max": round(float(max(errs)), 4),
            "lap_min": round(float(min(laps)), 2),
            "flat_max": round(float(max(flats)), 4),
        }

    val_stats = eval_split(val_df)
    test_stats = eval_split(test_df)

    features_fp16 = {
        k[len("features.") :]: v.half().cpu()
        for k, v in model.state_dict().items()
        if k.startswith("features.")
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features_state_dict": features_fp16,
            "centroids": torch.from_numpy(centroids),
            "pca_mean": torch.from_numpy(pca_mean),
            "pca_components": torch.from_numpy(pca_comps),
            "domain_cos_threshold": 0.64,
            "scope_cos_threshold": 0.65,
            "scope_pca_err_threshold": 0.54,
            "min_sharpness_lap_var": 5.0,
            "max_flat_ratio": 0.88,
            "calibration": {
                "train_samples": len(train_df),
                "n_clusters": n_clusters,
                "pca_components": pca_components,
                "val_stats": val_stats,
                "test_stats": test_stats,
            },
        },
        output_path,
    )

    summary = {
        "domain_gate_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "domain_cos_threshold": 0.64,
        "scope_cos_threshold": 0.65,
        "scope_pca_err_threshold": 0.54,
        "min_sharpness_lap_var": 5.0,
        "max_flat_ratio": 0.88,
        "val_stats": val_stats,
        "test_stats": test_stats,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "domain_gate_calibration.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(build_domain_gate(), indent=2))
