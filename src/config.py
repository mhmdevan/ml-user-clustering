# src/config.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence


# Project root is one level above src/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


@dataclass
class ClusteringConfig:
    """
    Configuration for the user clustering project.

    All paths are resolved relative to PROJECT_ROOT.
    """

    # --- Paths ---
    data_path: Path = PROJECT_ROOT / "data" / "mall_customers.csv"
    output_dir: Path = PROJECT_ROOT / "output"

    # --- Columns ---
    id_column: str | None = "CustomerID"
    numeric_features: List[str] = field(
        default_factory=lambda: [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
        ]
    )
    categorical_features: List[str] = field(
        default_factory=lambda: [
            "Gender",
        ]
    )

    # --- Clustering hyperparameters ---
    k_min: int = 2
    k_max: int = 10
    random_state: int = 42
    n_init: int = 10  # for KMeans

    # --- PCA ---
    pca_components: int = 2

    def k_range(self) -> list[int]:
        """
        Range of K (number of clusters) to evaluate.
        """
        return list(range(self.k_min, self.k_max + 1))


def get_default_config() -> ClusteringConfig:
    """
    Helper to create a default config instance.
    """
    return ClusteringConfig()
