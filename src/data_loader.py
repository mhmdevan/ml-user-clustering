# src/data_loader.py
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from .config import ClusteringConfig


def load_raw_data(cfg: ClusteringConfig) -> pd.DataFrame:
    """
    Load the raw mall customers dataset from CSV.

    Expects at least:
      - numeric_features defined in cfg.numeric_features
    Optionally:
      - id_column (e.g. "CustomerID")
      - categorical_features (e.g. "Gender")

    Raises:
        FileNotFoundError: if CSV does not exist
        KeyError: if required columns are missing
    """
    csv_path: Path = cfg.data_path

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded raw data from {csv_path}")
    print(f"[INFO] Raw shape: {df.shape[0]} rows × {df.shape[1]} columns")

    # Check required columns
    missing_numeric = [col for col in cfg.numeric_features if col not in df.columns]
    if missing_numeric:
        raise KeyError(
            f"Missing numeric feature columns in data: {missing_numeric}. "
            f"Available columns: {list(df.columns)}"
        )

    # Optional columns check (just for logging)
    if cfg.id_column and cfg.id_column not in df.columns:
        print(f"[WARN] id_column '{cfg.id_column}' not found in data.")
    for cat_col in cfg.categorical_features:
        if cat_col not in df.columns:
            print(f"[WARN] categorical column '{cat_col}' not found in data.")

    return df


def build_feature_matrix(
    df: pd.DataFrame,
    cfg: ClusteringConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter and clean the DataFrame to build the numeric feature matrix.

    Returns:
        cleaned_df: original DataFrame filtered to rows with all numeric features present.
        X_numeric: DataFrame with only numeric feature columns.

    Notes:
        - We deliberately do not include identifier-like columns (CustomerID)
          or any future/target columns in the clustering feature matrix
          to avoid degenerate clusters based on IDs or leakage from future behavior.
    """
    # Work on a copy to avoid side effects
    df_copy = df.copy()

    # Keep only rows with non-missing numeric features
    before_rows = df_copy.shape[0]
    df_copy = df_copy.dropna(subset=cfg.numeric_features)
    after_rows = df_copy.shape[0]
    dropped_rows = before_rows - after_rows

    if dropped_rows > 0:
        print(
            f"[CLEAN] Dropped {dropped_rows} rows with missing numeric features "
            f"({before_rows} → {after_rows})"
        )
    else:
        print("[CLEAN] No rows dropped due to missing numeric features")

    # Reset index for consistent downstream processing
    df_copy = df_copy.reset_index(drop=True)

    # Build numeric feature DataFrame
    X_numeric = df_copy[cfg.numeric_features].astype("float64")

    print(f"[INFO] Numeric feature matrix shape: {X_numeric.shape[0]} × {X_numeric.shape[1]}")
    print(f"[INFO] Numeric features used: {cfg.numeric_features}")

    return df_copy, X_numeric
