"""
Model Training, Evaluation, and Selection Module.

Models implemented:
  - Logistic Regression
  - Gradient Boosting Classifier

Evaluation metrics:
  - ROC-AUC, Precision, Recall, F1-score
"""

import logging
import pickle
import os
import numpy as np
import pandas as pd
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics         import (
    roc_auc_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

from config import RANDOM_SEED, TEST_SIZE, TARGET_COLUMN, MODEL_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def build_models() -> dict:
    """Return a dict of model name -> unfitted estimator."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            solver="lbfgs",
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_SEED,
        ),
    }


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all feature columns (exclude patient_id and target)."""
    exclude = {"patient_id", TARGET_COLUMN}
    return [c for c in df.columns if c not in exclude]


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    logger.info(
        f"Data split — train: {len(X_train)}, test: {len(X_test)}, "
        f"positive rate train: {y_train.mean():.2%}, test: {y_test.mean():.2%}"
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """Compute and log evaluation metrics for a fitted model."""
    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model":     model_name,
        "roc_auc":   round(roc_auc_score(y_test, y_prob),   4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred,     zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred,         zero_division=0), 4),
    }

    logger.info(f"\n{'='*50}")
    logger.info(f"Model: {model_name}")
    logger.info(f"  ROC-AUC  : {metrics['roc_auc']}")
    logger.info(f"  Precision: {metrics['precision']}")
    logger.info(f"  Recall   : {metrics['recall']}")
    logger.info(f"  F1-Score : {metrics['f1_score']}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred, zero_division=0)}")
    logger.info(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    return metrics


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    cv: int = 5,
) -> float:
    """Run stratified k-fold CV and return mean ROC-AUC."""
    skf    = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    mean_auc = scores.mean()
    logger.info(
        f"[CV] {model_name} — {cv}-fold AUC: {scores.round(4)} | mean={mean_auc:.4f}"
    )
    return mean_auc


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(model, model_name: str) -> str:
    """Pickle a fitted model to MODEL_DIR."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved: {path}")
    return path


def load_model(model_name: str):
    """Load a pickled model from MODEL_DIR."""
    path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded: {path}")
    return model


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train_and_evaluate(
    df: pd.DataFrame,
) -> tuple[dict, dict, pd.DataFrame, pd.Series]:
    """
    Train all models, evaluate, and return the best model + metrics.

    Returns:
        best_model_name (str),
        fitted_models   (dict: name -> model),
        all_metrics     (list of metric dicts),
        X_test, y_test  (for downstream use)
    """
    X_train, X_test, y_train, y_test = split_data(df)
    models      = build_models()
    fitted      = {}
    all_metrics = []

    for name, model in models.items():
        logger.info(f"\nTraining: {name}")
        model.fit(X_train, y_train)
        fitted[name] = model
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics.append(metrics)
        save_model(model, name)

    # Select best model by ROC-AUC
    best = max(all_metrics, key=lambda m: m["roc_auc"])
    best_name = best["model"]
    logger.info(f"\nBest model: {best_name} (ROC-AUC={best['roc_auc']})")

    metrics_df = pd.DataFrame(all_metrics).set_index("model")
    return best_name, fitted, metrics_df, X_test, y_test
