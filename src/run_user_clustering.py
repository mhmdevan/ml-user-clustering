# src/run_user_clustering.py
from __future__ import annotations

from .config import get_default_config
from .clustering_models import run_clustering_pipeline


def main() -> None:
    """
    Entry point for running the full user clustering pipeline.

    Usage:
        python -m src.run_user_clustering
    """
    cfg = get_default_config()
    artifacts = run_clustering_pipeline(cfg)

    print(
        f"[SUMMARY] Best model: {artifacts.best_model_name.upper()} "
        f"with k={artifacts.best_k}"
    )
    print(
        "[SUMMARY] Cluster summary head:\n",
        artifacts.cluster_summary.head(),
    )


if __name__ == "__main__":
    main()
