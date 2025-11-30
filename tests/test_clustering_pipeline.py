# tests/test_clustering_pipeline.py

from pathlib import Path
import json

import pandas as pd

from src import run_user_clustering


def test_clustering_pipeline_end_to_end():
    """
    End-to-end test for the user clustering pipeline.

    It should:
      - run without errors
      - produce clustering artifacts on disk (CSVs, plots, metrics JSON)
      - metrics JSON must have sensible structure
      - summary CSVs must contain expected columns and non-trivial clusters
    """
    # 1) Run the full pipeline (what we really care about is side effects on disk)
    artifacts = run_user_clustering.run_clustering_pipeline()
    assert artifacts is not None

    # 2) Resolve project root from this test file location
    project_root: Path = Path(__file__).resolve().parents[1]

    summary_dir = project_root / "output" / "summary"
    metrics_dir = project_root / "output" / "metrics"
    plots_dir = project_root / "output" / "plots"

    customers_path = summary_dir / "customers_with_clusters.csv"
    cluster_summary_path = summary_dir / "cluster_summary.csv"
    metrics_path = metrics_dir / "clustering_metrics.json"
    elbow_path = plots_dir / "elbow_inertia.png"
    silhouette_path = plots_dir / "silhouette_kmeans_vs_gmm.png"
    pca_path = plots_dir / "pca_clusters.png"

    expected_files = [
        customers_path,
        cluster_summary_path,
        metrics_path,
        elbow_path,
        silhouette_path,
        pca_path,
    ]

    for path in expected_files:
        assert path.exists(), f"Expected artifact not found: {path}"

    # 3) Check cluster_summary structure
    cluster_summary = pd.read_csv(cluster_summary_path)

    assert cluster_summary.shape[0] >= 2, "Expected at least 2 clusters in summary"

    required_cols = [
        "cluster",
        "Age_count",
        "Age_mean",
        "Age_std",
        "Age_min",
        "Age_max",
        "Annual Income (k$)_mean",
        "Spending Score (1-100)_mean",
    ]
    for col in required_cols:
        assert col in cluster_summary.columns, f"Missing column in cluster_summary: {col}"

    # sanity check 
    assert cluster_summary["Age_mean"].between(0, 120).all()
    assert cluster_summary["Annual Income (k$)_mean"].between(0, 500).all()
    assert cluster_summary["Spending Score (1-100)_mean"].between(0, 100).all()

    # 4) Check customers_with_clusters structure
    customers_df = pd.read_csv(customers_path)
    assert customers_df.shape[0] >= 2, "customers_with_clusters seems too small"
    assert "cluster" in customers_df.columns, "customers_with_clusters missing 'cluster' column"
    assert customers_df["cluster"].nunique() >= 2, (
        "All customers ended up in one cluster, suspicious"
    )

    # 5) Check metrics JSON structure
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    # Top-level keys we expect from the current pipeline implementation
    for key in ("best_model_name", "best_k", "config", "kmeans", "gmm"):
        assert key in metrics_data, f"Missing '{key}' in clustering_metrics.json"

    best_model_name = metrics_data["best_model_name"]
    best_k = metrics_data["best_k"]

    assert best_model_name in {"kmeans", "gmm"}
    assert isinstance(best_k, int)
    assert 2 <= best_k <= 20

    config = metrics_data["config"]
    assert "numeric_features" in config
    assert config["numeric_features"]  # non-empty list
    assert "k_min" in config and "k_max" in config
    assert config["k_min"] <= config["k_max"]

    # Model-specific metrics
    for model_key in ("kmeans", "gmm"):
        assert model_key in metrics_data, f"Missing '{model_key}' block in metrics JSON"
        block = metrics_data[model_key]

        # Expected keys inside each model block
        for key in ("inertia", "silhouette", "davies_bouldin", "best_k", "best_silhouette"):
            assert key in block, f"'{model_key}' metrics missing '{key}'"

        inertia_dict = block["inertia"]
        sil_dict = block["silhouette"]
        db_dict = block["davies_bouldin"]

        assert isinstance(inertia_dict, dict)
        assert isinstance(sil_dict, dict) and len(sil_dict) >= 1
        assert isinstance(db_dict, dict) and len(db_dict) >= 1

        # Check per-K metrics for silhouette & davies_bouldin
        for k_str, sil_val in sil_dict.items():
            k_int = int(k_str)
            assert 2 <= k_int <= 20
            assert -1.0 <= float(sil_val) <= 1.0

        for k_str, db_val in db_dict.items():
            k_int = int(k_str)
            assert 2 <= k_int <= 20
            assert float(db_val) >= 0.0

        # Check best_k / best_silhouette consistency
        best_k_model = block["best_k"]
        best_sil_model = block["best_silhouette"]

        assert isinstance(best_k_model, int)
        assert 2 <= best_k_model <= 20
        assert -1.0 <= float(best_sil_model) <= 1.0

        assert str(best_k_model) in sil_dict
