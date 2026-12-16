"""Unsupervised exploratory clustering on unlabeled ISBI 2016 features."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR


def save_pca_plot(
    coords_train: np.ndarray,
    labels_train: np.ndarray,
    coords_test: np.ndarray,
    labels_test: np.ndarray,
    explained_ratio: np.ndarray,
    output_path: Path,
) -> None:
    """Save a 2D PCA scatter plot colored by cluster assignment."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=140)
    scatter_train = ax.scatter(
        coords_train[:, 0],
        coords_train[:, 1],
        c=labels_train,
        cmap="tab10",
        alpha=0.65,
        s=22,
        label="Train (900)",
    )
    ax.scatter(
        coords_test[:, 0],
        coords_test[:, 1],
        c=labels_test,
        cmap="tab10",
        marker="^",
        edgecolors="black",
        linewidths=0.4,
        alpha=0.8,
        s=30,
        label="Test (379)",
    )
    ax.set_title("ISBI 2016 Unsupervised PCA + K-Means Visual Clusters")
    ax.set_xlabel(f"PC1 ({explained_ratio[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained_ratio[1] * 100:.1f}% variance)")
    ax.legend(loc="best")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.colorbar(scatter_train, ax=ax, label="Cluster ID")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_unsupervised_analysis(
    features_path: Path = PROCESSED_DIR / "features.npz",
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Fit scaler, PCA, and silhouette-selected K-Means on train features."""
    data = np.load(features_path, allow_pickle=False)
    X_train = data["X_train"]
    train_ids = data["train_ids"]
    X_test = data["X_test"]
    test_ids = data["test_ids"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    n_components = min(10, X_train_s.shape[0], X_train_s.shape[1])
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    Z_train = pca.fit_transform(X_train_s)
    Z_test = pca.transform(X_test_s)

    sweep: list[dict[str, float | int]] = []
    best_k = 2
    best_score = -1.0
    best_model: KMeans | None = None

    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
        preds = km.fit_predict(Z_train)
        score = float(silhouette_score(Z_train, preds))
        sweep.append({"k": k, "silhouette_score": round(score, 4), "inertia": round(float(km.inertia_), 2)})
        if score > best_score:
            best_score = score
            best_k = k
            best_model = km

    assert best_model is not None
    train_clusters = best_model.predict(Z_train)
    test_clusters = best_model.predict(Z_test)

    train_counts = {str(k): int(v) for k, v in zip(*np.unique(train_clusters, return_counts=True))}
    test_counts = {str(k): int(v) for k, v in zip(*np.unique(test_clusters, return_counts=True))}

    reports_dir.mkdir(parents=True, exist_ok=True)
    clusters_df = pd.DataFrame(
        {
            "image_id": np.concatenate([train_ids, test_ids]),
            "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
            "cluster_id": np.concatenate([train_clusters, test_clusters]),
            "pc1": np.concatenate([Z_train[:, 0], Z_test[:, 0]]),
            "pc2": np.concatenate([Z_train[:, 1], Z_test[:, 1]]),
        }
    )
    clusters_df.to_csv(reports_dir / "unsupervised_clusters.csv", index=False)

    save_pca_plot(
        Z_train[:, :2],
        train_clusters,
        Z_test[:, :2],
        test_clusters,
        pca.explained_variance_ratio_,
        reports_dir / "pca_clusters.png",
    )

    summary = {
        "note": "Unsupervised visual clustering only; does not represent clinical diagnosis labels.",
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "feature_dim": int(X_train.shape[1]),
        "pca_components": int(n_components),
        "pca_cumulative_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "kmeans_sweep": sweep,
        "selected_k": best_k,
        "selected_silhouette": round(best_score, 4),
        "train_cluster_counts": train_counts,
        "test_cluster_counts": test_counts,
    }
    (reports_dir / "unsupervised_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_unsupervised_analysis()
    print(json.dumps(result, indent=2))
