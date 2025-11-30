# src/plotting.py
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np


def plot_elbow_curve(
    inertia_per_k: Dict[int, float],
    plots_dir: Path,
) -> None:
    """
    Plot the K-Means elbow curve (inertia vs K).

    inertia_per_k:
        dict mapping k → inertia
    """
    if not inertia_per_k:
        print("[PLOT] Skipping elbow curve: inertia_per_k is empty.")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)

    ks = sorted(inertia_per_k.keys())
    values = [inertia_per_k[k] for k in ks]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, values, marker="o")
    plt.xlabel("Number of clusters (k)", fontsize=11)
    plt.ylabel("Inertia (within-cluster SSE)", fontsize=11)
    plt.title("K-Means Elbow Curve", fontsize=13)
    plt.xticks(ks)
    plt.grid(alpha=0.3)

    out_path = plots_dir / "elbow_inertia.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    print(f"[PLOT] Saved elbow curve to {out_path}")


def plot_silhouette_comparison(
    silhouette_kmeans: Dict[int, float],
    silhouette_gmm: Dict[int, float],
    plots_dir: Path,
) -> None:
    """
    Plot silhouette score vs K for K-Means and GMM on the same figure.
    """
    plots_dir.mkdir(parents=True, exist_ok=True)

    ks = sorted(set(silhouette_kmeans.keys()) | set(silhouette_gmm.keys()))
    if not ks:
        print("[PLOT] Skipping silhouette comparison: no K values available.")
        return

    kmeans_vals = [silhouette_kmeans.get(k, np.nan) for k in ks]
    gmm_vals = [silhouette_gmm.get(k, np.nan) for k in ks]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, kmeans_vals, marker="o", label="K-Means")
    plt.plot(ks, gmm_vals, marker="s", label="GMM")

    plt.xlabel("Number of clusters (k)", fontsize=11)
    plt.ylabel("Silhouette score", fontsize=11)
    plt.title("Silhouette score vs K (K-Means vs GMM)", fontsize=13)
    plt.xticks(ks)
    plt.grid(alpha=0.3)
    plt.legend()

    out_path = plots_dir / "silhouette_kmeans_vs_gmm.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()

    print(f"[PLOT] Saved silhouette comparison to {out_path}")


def plot_pca_clusters(
    X_pca: np.ndarray,
    labels: np.ndarray,
    plots_dir: Path,
    title: str = "Clusters in PCA space",
) -> None:
    """
    Plot clusters in 2D PCA space.

    X_pca:
        2D projection of scaled features, shape (n_samples, 2).
    labels:
        cluster labels for each sample.
    """
    plots_dir.mkdir(parents=True, exist_ok=True)

    if X_pca.shape[1] < 2:
        raise ValueError(
            "X_pca must have at least 2 components for 2D visualization."
        )

    plt.figure(figsize=(8, 6))

    unique_clusters = np.unique(labels)
    for cluster_id in unique_clusters:
        mask = labels == cluster_id
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=40,
            alpha=0.7,
            label=f"Cluster {cluster_id}",
        )

    # Compute cluster centers in PCA space for visualization
    centers = []
    for cluster_id in unique_clusters:
        mask = labels == cluster_id
        centers.append(X_pca[mask].mean(axis=0))
    centers = np.vstack(centers)

    plt.scatter(
        centers[:, 0],
        centers[:, 1],
        s=200,
        marker="X",
        edgecolor="black",
        linewidths=1.5,
        alpha=0.9,
        label="Cluster centers",
    )

    plt.xlabel("PCA component 1", fontsize=11)
    plt.ylabel("PCA component 2", fontsize=11)
    plt.title(title, fontsize=13)
    plt.grid(alpha=0.3)
    plt.legend()

    out_path = plots_dir / "pca_clusters.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

    print(f"[PLOT] Saved PCA cluster scatter to {out_path}")
