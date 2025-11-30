# src/clustering_models.py
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

from .config import ClusteringConfig
from .data_loader import load_raw_data, build_feature_matrix
from .plotting import (
    plot_elbow_curve,
    plot_silhouette_comparison,
    plot_pca_clusters,
)


@dataclass
class ModelKMetrics:
    """
    Metrics for a given clustering model evaluated across multiple K values.

    inertia: only for K-Means (GMM will keep this dict empty).
    silhouette: silhouette score per K.
    davies_bouldin: Davies–Bouldin index per K.
    """

    inertia: Dict[int, float]
    silhouette: Dict[int, float]
    davies_bouldin: Dict[int, float]


@dataclass
class ClusteringArtifacts:
    """
    All important artifacts produced by the clustering pipeline.

    This can be returned from the main pipeline function and optionally
    used in tests or interactive exploration.
    """

    cfg: ClusteringConfig
    scaler: StandardScaler
    X_scaled: np.ndarray

    best_model_name: str  # "kmeans" or "gmm"
    best_k: int
    best_labels: np.ndarray

    metrics_kmeans: ModelKMetrics
    metrics_gmm: ModelKMetrics

    X_pca: np.ndarray  # shape: (n_samples, 2)
    customers_with_clusters: pd.DataFrame
    cluster_summary: pd.DataFrame


def scale_features(X_numeric: pd.DataFrame) -> Tuple[StandardScaler, np.ndarray]:
    """
    Fit StandardScaler on numeric features and transform the data.

    Returns:
        scaler: fitted StandardScaler
        X_scaled: np.ndarray of shape (n_samples, n_features)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_numeric.values)

    print(
        f"[SCALE] Fitted StandardScaler on {X_numeric.shape[0]} samples, "
        f"{X_numeric.shape[1]} features"
    )
    return scaler, X_scaled


def evaluate_kmeans(
    X_scaled: np.ndarray,
    cfg: ClusteringConfig,
) -> Tuple[ModelKMetrics, Dict[int, np.ndarray]]:
    """
    Run K-Means for each K in cfg.k_range() and compute metrics.

    Returns:
        metrics: ModelKMetrics with inertia/silhouette/Davies–Bouldin per K
        labels_per_k: mapping K → cluster labels for all points
    """
    inertia: Dict[int, float] = {}
    silhouette: Dict[int, float] = {}
    davies: Dict[int, float] = {}
    labels_per_k: Dict[int, np.ndarray] = {}

    print("\n[MODEL] Evaluating K-Means across K range:")
    for k in cfg.k_range():
        model = KMeans(
            n_clusters=k,
            random_state=cfg.random_state,
            n_init=cfg.n_init,
        )
        labels = model.fit_predict(X_scaled)

        inertia_k = float(model.inertia_)
        silhouette_k = float(silhouette_score(X_scaled, labels))
        davies_k = float(davies_bouldin_score(X_scaled, labels))

        inertia[k] = inertia_k
        silhouette[k] = silhouette_k
        davies[k] = davies_k
        labels_per_k[k] = labels

        print(
            f"  [KMEANS] k={k:2d} | inertia={inertia_k:9.2f} "
            f"| silhouette={silhouette_k: .3f} | davies_bouldin={davies_k: .3f}"
        )

    metrics = ModelKMetrics(inertia=inertia, silhouette=silhouette, davies_bouldin=davies)
    return metrics, labels_per_k


def evaluate_gmm(
    X_scaled: np.ndarray,
    cfg: ClusteringConfig,
) -> Tuple[ModelKMetrics, Dict[int, np.ndarray]]:
    """
    Run Gaussian Mixture Model (GMM) for each K in cfg.k_range() and compute metrics.

    Returns:
        metrics: ModelKMetrics (inertia dict will remain empty)
        labels_per_k: mapping K → cluster labels for all points
    """
    silhouette: Dict[int, float] = {}
    davies: Dict[int, float] = {}
    labels_per_k: Dict[int, np.ndarray] = {}

    print("\n[MODEL] Evaluating GaussianMixture across K range:")
    for k in cfg.k_range():
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=cfg.random_state,
        )
        gmm.fit(X_scaled)
        labels = gmm.predict(X_scaled)

        silhouette_k = float(silhouette_score(X_scaled, labels))
        davies_k = float(davies_bouldin_score(X_scaled, labels))

        silhouette[k] = silhouette_k
        davies[k] = davies_k
        labels_per_k[k] = labels

        print(
            f"  [GMM]    k={k:2d} | silhouette={silhouette_k: .3f} "
            f"| davies_bouldin={davies_k: .3f}"
        )

    metrics = ModelKMetrics(inertia={}, silhouette=silhouette, davies_bouldin=davies)
    return metrics, labels_per_k


def choose_best_k(silhouette_per_k: Dict[int, float]) -> int:
    """
    Choose the best K based on maximum silhouette score.

    In case of ties, the smallest K is selected (simpler segmentation).
    """
    if not silhouette_per_k:
        raise ValueError("Empty silhouette_per_k dict; cannot choose best K.")

    best_k = max(silhouette_per_k.keys(), key=lambda k: (silhouette_per_k[k], -k))
    return best_k


def compute_cluster_summary(
    df: pd.DataFrame,
    cfg: ClusteringConfig,
    labels: np.ndarray,
) -> pd.DataFrame:
    """
    Build a human-readable summary table for each cluster:

    For each cluster and each numeric feature:
      - count, mean, std, min, max

    This is what you show to a product manager to explain each user segment.
    """
    df_with_clusters = df.copy()
    df_with_clusters["cluster"] = labels

    grouped = df_with_clusters.groupby("cluster")[cfg.numeric_features].agg(
        ["count", "mean", "std", "min", "max"]
    )

    # Flatten multi-index columns: (Age, mean) → Age_mean
    grouped.columns = [
        f"{feature}_{stat}" for feature, stat in grouped.columns.to_flat_index()
    ]

    grouped = grouped.reset_index()
    return grouped


def run_clustering_pipeline(cfg: ClusteringConfig | None = None) -> ClusteringArtifacts:
    """
    Full end-to-end clustering pipeline:

    1. Load raw data.
    2. Build numeric feature matrix and drop rows with missing values.
    3. Scale features with StandardScaler.
    4. Run K-Means and GMM over a range of K.
    5. Compute metrics (inertia, silhouette, Davies–Bouldin).
    6. Choose best K for each model by silhouette.
    7. Choose best model (K-Means vs GMM) by best silhouette.
    8. Run PCA (2D) for visualization.
    9. Build and save:
       - customers_with_clusters.csv
       - cluster_summary.csv
       - clustering_metrics.json
       - elbow & silhouette plots
       - PCA scatter plot
    """
    if cfg is None:
        cfg = ClusteringConfig()

    # --- 1. Load data ---
    df_raw = load_raw_data(cfg)

    # --- 2. Build numeric feature matrix ---
    df_clean, X_numeric = build_feature_matrix(df_raw, cfg)

    # --- 3. Scale features ---
    scaler, X_scaled = scale_features(X_numeric)

    # --- Prepare output directories ---
    output_dir: Path = cfg.output_dir
    plots_dir: Path = output_dir / "plots"
    metrics_dir: Path = output_dir / "metrics"
    summary_dir: Path = output_dir / "summary"

    for d in (plots_dir, metrics_dir, summary_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- 4. Run models across K range ---
    metrics_kmeans, labels_kmeans = evaluate_kmeans(X_scaled, cfg)
    metrics_gmm, labels_gmm = evaluate_gmm(X_scaled, cfg)

    # --- 5. Choose best K for each model ---
    best_k_kmeans = choose_best_k(metrics_kmeans.silhouette)
    best_k_gmm = choose_best_k(metrics_gmm.silhouette)

    best_sil_kmeans = metrics_kmeans.silhouette[best_k_kmeans]
    best_sil_gmm = metrics_gmm.silhouette[best_k_gmm]

    print(
        f"\n[SELECT] Best K for K-Means: k={best_k_kmeans}, silhouette={best_sil_kmeans:.3f}"
    )
    print(
        f"[SELECT] Best K for GMM:     k={best_k_gmm}, silhouette={best_sil_gmm:.3f}"
    )

    # --- 6. Choose best model overall ---
    if best_sil_kmeans >= best_sil_gmm:
        best_model_name = "kmeans"
        best_k = best_k_kmeans
        best_labels = labels_kmeans[best_k]
    else:
        best_model_name = "gmm"
        best_k = best_k_gmm
        best_labels = labels_gmm[best_k]

    print(
        f"\n[SELECT] Best model: {best_model_name.upper()} with k={best_k} "
        f"(silhouette={max(best_sil_kmeans, best_sil_gmm):.3f})"
    )

    # --- 7. PCA for visualization ---
    if cfg.pca_components < 2:
        raise ValueError("pca_components must be at least 2 for 2D visualization.")

    pca = PCA(n_components=cfg.pca_components, random_state=cfg.random_state)
    X_pca = pca.fit_transform(X_scaled)
    print(
        f"[PCA] Fitted PCA with {cfg.pca_components} components; "
        f"explained variance ratio (first 2): {pca.explained_variance_ratio_[:2]}"
    )

    # --- 8. Build cluster summary ---
    customers_with_clusters = df_clean.copy()
    customers_with_clusters["cluster"] = best_labels

    cluster_summary = compute_cluster_summary(
        df_clean,
        cfg,
        labels=best_labels,
    )

    # --- 9. Save tables ---
    customers_csv = summary_dir / "customers_with_clusters.csv"
    summary_csv = summary_dir / "cluster_summary.csv"

    customers_with_clusters.to_csv(customers_csv, index=False)
    cluster_summary.to_csv(summary_csv, index=False)

    print(f"[SAVE] Saved customers_with_clusters to {customers_csv}")
    print(f"[SAVE] Saved cluster_summary to {summary_csv}")

    # --- 10. Save metrics as JSON ---
    metrics_output = {
        "config": {
            "numeric_features": cfg.numeric_features,
            "k_min": cfg.k_min,
            "k_max": cfg.k_max,
        },
        "best_model_name": best_model_name,
        "best_k": best_k,
        "kmeans": {
            "inertia": metrics_kmeans.inertia,
            "silhouette": metrics_kmeans.silhouette,
            "davies_bouldin": metrics_kmeans.davies_bouldin,
            "best_k": best_k_kmeans,
            "best_silhouette": best_sil_kmeans,
        },
        "gmm": {
            "inertia": metrics_gmm.inertia,  # will be empty dict
            "silhouette": metrics_gmm.silhouette,
            "davies_bouldin": metrics_gmm.davies_bouldin,
            "best_k": best_k_gmm,
            "best_silhouette": best_sil_gmm,
        },
    }

    metrics_path = metrics_dir / "clustering_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_output, f, indent=2)

    print(f"[SAVE] Saved clustering metrics to {metrics_path}")

    # --- 11. Plots ---
    plot_elbow_curve(metrics_kmeans.inertia, plots_dir)
    plot_silhouette_comparison(
        silhouette_kmeans=metrics_kmeans.silhouette,
        silhouette_gmm=metrics_gmm.silhouette,
        plots_dir=plots_dir,
    )
    plot_pca_clusters(
        X_pca=X_pca,
        labels=best_labels,
        plots_dir=plots_dir,
        title=f"User clusters in PCA space (best={best_model_name.upper()}, k={best_k})",
    )

    # --- 12. Return artifacts for optional interactive use/tests ---
    artifacts = ClusteringArtifacts(
        cfg=cfg,
        scaler=scaler,
        X_scaled=X_scaled,
        best_model_name=best_model_name,
        best_k=best_k,
        best_labels=best_labels,
        metrics_kmeans=metrics_kmeans,
        metrics_gmm=metrics_gmm,
        X_pca=X_pca,
        customers_with_clusters=customers_with_clusters,
        cluster_summary=cluster_summary,
    )

    print("\n[DONE] Clustering pipeline finished successfully.")
    return artifacts
