"""
Data Preprocessing & Feature Engineering Module.

Steps:
  1. Schema validation
  2. Missing value imputation (median for numerics, mode for categoricals)
  3. Categorical encoding (gender, symptoms, medical_history)
  4. Derived / engineered features
  5. Normalization of numerical features
  6. Abnormal reading flags
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import REQUIRED_COLUMNS, TARGET_COLUMN, ABNORMAL_THRESHOLDS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if required columns are missing."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"[Preprocessor] Missing required columns: {missing}")
    logger.info("Schema validation passed.")


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

NUMERIC_COLS = ["age", "blood_pressure", "heart_rate", "glucose_level", "cholesterol"]
CATEGORICAL_COLS = ["gender"]


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values: median for numerics, mode for categoricals."""
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            median_val = df[col].median()
            n_missing  = df[col].isna().sum()
            df[col].fillna(median_val, inplace=True)
            logger.info(f"Imputed {n_missing} missing values in '{col}' with median={median_val:.2f}")

    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            mode_val  = df[col].mode()[0]
            n_missing = df[col].isna().sum()
            df[col].fillna(mode_val, inplace=True)
            logger.info(f"Imputed {n_missing} missing values in '{col}' with mode='{mode_val}'")

    return df


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------

def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode gender column."""
    df = df.copy()
    dummies = pd.get_dummies(df["gender"], prefix="gender", drop_first=False, dtype=int)
    df = pd.concat([df.drop(columns=["gender"]), dummies], axis=1)
    logger.info(f"Encoded gender into columns: {list(dummies.columns)}")
    return df


def encode_multi_label(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    """
    Encode pipe-separated multi-label string columns into binary indicator columns.
    E.g. 'chest_pain|fatigue' -> symptom_chest_pain=1, symptom_fatigue=1
    """
    df = df.copy()
    df[col] = df[col].fillna("none")
    all_labels = set()
    df[col].str.split("|").apply(all_labels.update)

    for label in sorted(all_labels):
        col_name = f"{prefix}_{label}"
        df[col_name] = df[col].str.contains(label, regex=False).astype(int)

    df.drop(columns=[col], inplace=True)
    logger.info(f"Encoded '{col}' into {len(all_labels)} binary columns.")
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived clinical features."""
    df = df.copy()

    # Abnormal reading flags
    bp  = ABNORMAL_THRESHOLDS["blood_pressure"]
    hr  = ABNORMAL_THRESHOLDS["heart_rate"]
    gl  = ABNORMAL_THRESHOLDS["glucose_level"]
    cho = ABNORMAL_THRESHOLDS["cholesterol"]

    df["flag_high_bp"]          = (df["blood_pressure"] >= bp["high"]).astype(int)
    df["flag_low_bp"]           = (df["blood_pressure"] <= bp["low"]).astype(int)
    df["flag_high_hr"]          = (df["heart_rate"]     >= hr["high"]).astype(int)
    df["flag_low_hr"]           = (df["heart_rate"]     <= hr["low"]).astype(int)
    df["flag_high_glucose"]     = (df["glucose_level"]  >= gl["high"]).astype(int)
    df["flag_low_glucose"]      = (df["glucose_level"]  <= gl["low"]).astype(int)
    df["flag_high_cholesterol"] = (df["cholesterol"]    >= cho["high"]).astype(int)

    # Aggregated health risk score (0-7 range)
    df["health_risk_score"] = (
        df["flag_high_bp"] + df["flag_low_bp"] +
        df["flag_high_hr"] + df["flag_low_hr"] +
        df["flag_high_glucose"] + df["flag_low_glucose"] +
        df["flag_high_cholesterol"]
    )

    # Age group buckets
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 30, 45, 60, 75, 120],
        labels=["18-30", "31-45", "46-60", "61-75", "75+"],
    ).astype(str)

    # Pulse pressure proxy (BP - HR difference)
    df["bp_hr_ratio"] = df["blood_pressure"] / df["heart_rate"].replace(0, np.nan)

    # Glucose-cholesterol interaction
    df["glucose_cholesterol_product"] = df["glucose_level"] * df["cholesterol"] / 10000

    logger.info("Feature engineering complete.")
    return df


def encode_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode age_group."""
    df = df.copy()
    dummies = pd.get_dummies(df["age_group"], prefix="age_group", drop_first=False, dtype=int)
    df = pd.concat([df.drop(columns=["age_group"]), dummies], axis=1)
    return df


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

SCALE_COLS = [
    "age", "blood_pressure", "heart_rate", "glucose_level",
    "cholesterol", "health_risk_score", "bp_hr_ratio",
    "glucose_cholesterol_product",
]


def normalize_features(
    df: pd.DataFrame,
    scaler: StandardScaler = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Standardize numerical features.

    Args:
        df:     Input DataFrame.
        scaler: Pre-fitted scaler (used during inference).
        fit:    If True, fit a new scaler on df.

    Returns:
        (scaled_df, scaler)
    """
    df = df.copy()
    cols_present = [c for c in SCALE_COLS if c in df.columns]

    if fit or scaler is None:
        scaler = StandardScaler()
        df[cols_present] = scaler.fit_transform(df[cols_present])
        logger.info(f"Fitted and applied StandardScaler to {cols_present}")
    else:
        df[cols_present] = scaler.transform(df[cols_present])
        logger.info(f"Applied existing StandardScaler to {cols_present}")

    return df, scaler


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    scaler: StandardScaler = None,
    fit_scaler: bool = True,
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Run the full preprocessing pipeline.

    Args:
        df:          Raw patient DataFrame.
        scaler:      Optional pre-fitted scaler for inference mode.
        fit_scaler:  Fit a new scaler if True (training mode).

    Returns:
        (processed_df, scaler)
    """
    validate_schema(df)
    df = impute_missing(df)
    df = engineer_features(df)
    df = encode_gender(df)
    df = encode_multi_label(df, "symptoms",        prefix="symptom")
    df = encode_multi_label(df, "medical_history", prefix="history")
    df = encode_age_group(df)
    df, scaler = normalize_features(df, scaler=scaler, fit=fit_scaler)
    logger.info(f"Preprocessing complete. Shape: {df.shape}")
    return df, scaler
