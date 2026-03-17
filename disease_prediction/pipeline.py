"""
Disease Prediction System — End-to-End Pipeline Orchestrator.

Usage:
    python pipeline.py                        # generate synthetic data + full run
    python pipeline.py --data path/to/data.csv  # use existing CSV

Assumptions & Limitations:
  - Input CSV must contain the columns defined in config.REQUIRED_COLUMNS.
  - 'diagnosis' column (0/1) must be present for training; omit for inference-only mode.
  - Synthetic data is generated when no --data argument is provided.
  - Models are persisted to outputs/models/ and reused on subsequent runs.
  - Scaler is fitted on training data and applied consistently to test/inference data.
  - System is designed for binary classification (disease present / absent).
  - Performance degrades on highly imbalanced datasets without resampling (future work).
"""

import argparse
import json
import logging
import os
import sys
import time
import pickle

import pandas as pd

from config import (
    LOG_DIR, OUTPUT_DIR, MODEL_DIR, VIZ_DIR,
    TARGET_COLUMN, RANDOM_SEED,
)
from data_generator import generate_patient_data
from preprocessor   import preprocess
from models         import train_and_evaluate, get_feature_columns
from predictor      import run_prediction_pipeline
from visualizer     import generate_all_visualizations


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "pipeline.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Load patient CSV with basic validation."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded data: {path} — shape={df.shape}")
    return df


def save_scaler(scaler, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)


def print_summary(result_df: pd.DataFrame, metrics_df: pd.DataFrame, elapsed: float) -> None:
    """Print a concise run summary to stdout."""
    print("\n" + "=" * 60)
    print("  DISEASE PREDICTION SYSTEM — RUN SUMMARY")
    print("=" * 60)
    print(f"  Total patients processed : {len(result_df)}")
    print(f"  High-risk patients       : {(result_df['risk_level'] == 'high').sum()}")
    print(f"  Medium-risk patients     : {(result_df['risk_level'] == 'medium').sum()}")
    print(f"  Low-risk patients        : {(result_df['risk_level'] == 'low').sum()}")
    print()
    print("  Model Performance:")
    print(metrics_df.to_string())
    print()
    print(f"  Elapsed time             : {elapsed:.1f}s")
    print(f"  Outputs saved to         : {OUTPUT_DIR}/")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(data_path: str = None, n_synthetic: int = 1000) -> dict:
    """
    Execute the full disease prediction pipeline.

    Args:
        data_path:    Path to patient CSV. If None, synthetic data is generated.
        n_synthetic:  Number of synthetic records to generate if no data_path.

    Returns:
        dict with keys: best_model, metrics, n_high_risk, output_files
    """
    start = time.time()

    # ── 1. Data loading ──────────────────────────────────────────────────
    if data_path:
        df_raw = load_data(data_path)
    else:
        logger.info("No data path provided — generating synthetic patient data.")
        df_raw = generate_patient_data(n_patients=n_synthetic, save=True)

    has_labels = TARGET_COLUMN in df_raw.columns
    logger.info(f"Target column present: {has_labels}")

    # ── 2. Preprocessing ─────────────────────────────────────────────────
    logger.info("Starting preprocessing...")
    df_processed, scaler = preprocess(df_raw, fit_scaler=True)

    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    save_scaler(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    # ── 3. Training & evaluation ─────────────────────────────────────────
    if not has_labels:
        logger.error(
            "No 'diagnosis' column found. Cannot train models. "
            "Provide labeled data or use a pre-trained model."
        )
        sys.exit(1)

    logger.info("Starting model training and evaluation...")
    best_model_name, fitted_models, metrics_df, X_test, y_test = train_and_evaluate(df_processed)

    # ── 4. Prediction ─────────────────────────────────────────────────────
    logger.info("Running predictions on full dataset...")
    feature_names = get_feature_columns(df_processed)
    result_df     = run_prediction_pipeline(
        model         = fitted_models[best_model_name],
        df_processed  = df_processed,
        df_raw        = df_raw,
        feature_names = feature_names,
    )

    # ── 5. Visualizations ─────────────────────────────────────────────────
    logger.info("Generating visualizations...")
    viz_paths = generate_all_visualizations(
        fitted_models   = fitted_models,
        best_model_name = best_model_name,
        feature_names   = feature_names,
        result_df       = result_df,
        df_raw          = df_raw,
        X_test          = X_test,
        y_test          = y_test,
        metrics_df      = metrics_df,
    )

    # ── 6. Summary ────────────────────────────────────────────────────────
    elapsed = time.time() - start
    print_summary(result_df, metrics_df, elapsed)

    return {
        "best_model":   best_model_name,
        "metrics":      metrics_df.to_dict(),
        "n_high_risk":  int((result_df["risk_level"] == "high").sum()),
        "output_files": {
            "predictions":      "outputs/predictions.json",
            "high_risk_report": "outputs/high_risk_patients.csv",
            "visualizations":   viz_paths,
            "log":              os.path.join(LOG_DIR, "pipeline.log"),
        },
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger = setup_logging()

    parser = argparse.ArgumentParser(
        description="Disease Prediction System — End-to-End Pipeline"
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to patient CSV file. Omit to use synthetic data.",
    )
    parser.add_argument(
        "--n-patients", type=int, default=1000,
        help="Number of synthetic patients to generate (default: 1000).",
    )
    args = parser.parse_args()

    try:
        result = run_pipeline(data_path=args.data, n_synthetic=args.n_patients)
        logger.info("Pipeline completed successfully.")
        logger.info(f"Result summary: {json.dumps({k: v for k, v in result.items() if k != 'output_files'}, indent=2)}")
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)
