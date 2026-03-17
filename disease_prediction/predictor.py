"""
Prediction & Risk Classification Module.

Responsibilities:
  - Generate disease probability scores for each patient
  - Classify patients into Low / Medium / High risk tiers
  - Identify top contributing features (feature importance / coefficients)
  - Produce structured JSON output and prioritized CSV report
"""

import json
import logging
import os
import numpy as np
import pandas as pd

from config import RISK_THRESHOLDS, TARGET_COLUMN, PRED_FILE, REPORT_FILE, OUTPUT_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------

def classify_risk(probability: float) -> str:
    """Map a probability score to a risk tier label."""
    for level, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= probability < hi:
            return level
    return "high"  # fallback for probability == 1.0


# ---------------------------------------------------------------------------
# Feature contribution
# ---------------------------------------------------------------------------

def get_feature_importances(model, feature_names: list[str]) -> pd.Series:
    """
    Extract feature importances or coefficients from a fitted model.

    Returns a Series sorted by absolute importance descending.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        logger.warning("Model does not expose feature importances or coefficients.")
        return pd.Series(dtype=float)

    return (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
    )


def top_factors(
    model,
    patient_row: pd.Series,
    feature_names: list[str],
    top_n: int = 5,
) -> list[str]:
    """
    Return the top_n feature names most influential for a single patient.
    Uses global feature importance weighted by the patient's feature values.
    """
    importances = get_feature_importances(model, feature_names)
    if importances.empty:
        return []

    # Weight importance by absolute feature value for this patient
    patient_vals = pd.to_numeric(patient_row[feature_names], errors="coerce").fillna(0).abs()
    weighted     = (importances * patient_vals).astype(float)
    return weighted.nlargest(top_n).index.tolist()


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------

def predict_batch(
    model,
    df_processed: pd.DataFrame,
    df_raw: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Run predictions on a processed DataFrame.

    Args:
        model:         Fitted sklearn model.
        df_processed:  Preprocessed feature DataFrame (includes patient_id).
        df_raw:        Original raw DataFrame (for readable output).
        feature_names: List of feature column names used during training.

    Returns:
        DataFrame with columns:
          patient_id, disease_risk, risk_level, top_factors
    """
    X = df_processed[feature_names].fillna(0)

    probabilities = model.predict_proba(X)[:, 1]
    risk_levels   = [classify_risk(p) for p in probabilities]

    results = []
    for i, (_, row) in enumerate(df_processed.iterrows()):
        factors = top_factors(model, row, feature_names)
        results.append({
            "patient_id":   df_processed["patient_id"].iloc[i],
            "disease_risk": round(float(probabilities[i]), 4),
            "risk_level":   risk_levels[i],
            "top_factors":  factors,
        })

    result_df = pd.DataFrame(results)
    logger.info(
        f"Predictions complete. Risk distribution:\n"
        f"{result_df['risk_level'].value_counts().to_string()}"
    )
    return result_df


# ---------------------------------------------------------------------------
# Output generation
# ---------------------------------------------------------------------------

def save_predictions_json(result_df: pd.DataFrame) -> str:
    """Save all predictions to a structured JSON file."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    records = result_df.to_dict(orient="records")
    with open(PRED_FILE, "w") as f:
        json.dump(records, f, indent=2)

    logger.info(f"Predictions saved to {PRED_FILE}")
    return PRED_FILE


def save_high_risk_report(result_df: pd.DataFrame, df_raw: pd.DataFrame) -> str:
    """
    Save a prioritized CSV of high-risk patients, sorted by disease_risk descending.
    Merges raw clinical data for context.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    high_risk = result_df[result_df["risk_level"] == "high"].copy()
    high_risk = high_risk.sort_values("disease_risk", ascending=False)

    # Merge with raw data for clinical context
    raw_cols  = ["patient_id", "age", "gender", "blood_pressure",
                 "heart_rate", "glucose_level", "cholesterol",
                 "symptoms", "medical_history"]
    available = [c for c in raw_cols if c in df_raw.columns]
    merged    = high_risk.merge(df_raw[available], on="patient_id", how="left")

    merged.to_csv(REPORT_FILE, index=False)
    logger.info(f"High-risk report saved to {REPORT_FILE} ({len(merged)} patients)")
    return REPORT_FILE


def run_prediction_pipeline(
    model,
    df_processed: pd.DataFrame,
    df_raw: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Full prediction pipeline: predict -> classify -> save outputs.

    Returns:
        result_df with patient_id, disease_risk, risk_level, top_factors
    """
    result_df = predict_batch(model, df_processed, df_raw, feature_names)
    save_predictions_json(result_df)
    save_high_risk_report(result_df, df_raw)
    return result_df
