"""
Configuration constants for the Disease Prediction System.
"""

# Reproducibility
RANDOM_SEED = 42

# Data split
TEST_SIZE = 0.2

# Risk thresholds (probability)
RISK_THRESHOLDS = {
    "low":    (0.0, 0.35),
    "medium": (0.35, 0.65),
    "high":   (0.65, 1.01),
}

# Feature columns expected in input CSV
REQUIRED_COLUMNS = [
    "patient_id", "age", "gender", "blood_pressure",
    "heart_rate", "glucose_level", "cholesterol",
    "symptoms", "medical_history",
]
TARGET_COLUMN = "diagnosis"

# Abnormal reading thresholds (clinical reference ranges)
ABNORMAL_THRESHOLDS = {
    "blood_pressure": {"high": 140, "low": 90},
    "heart_rate":     {"high": 100, "low": 60},
    "glucose_level":  {"high": 126, "low": 70},
    "cholesterol":    {"high": 240, "low": 0},
}

# Paths
DATA_DIR    = "data"
OUTPUT_DIR  = "outputs"
LOG_DIR     = "logs"
MODEL_DIR   = "outputs/models"
VIZ_DIR     = "outputs/visualizations"
PRED_FILE   = "outputs/predictions.json"
REPORT_FILE = "outputs/high_risk_patients.csv"
