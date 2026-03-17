"""
Synthetic patient data generator for testing and demonstration.
Generates realistic patient records with clinical features.
"""

import numpy as np
import pandas as pd
import os
from config import RANDOM_SEED, DATA_DIR


SYMPTOMS_POOL = [
    "chest_pain", "fatigue", "shortness_of_breath", "dizziness",
    "nausea", "headache", "blurred_vision", "palpitations", "none",
]

HISTORY_POOL = [
    "diabetes", "hypertension", "heart_disease", "obesity",
    "asthma", "none", "stroke", "kidney_disease",
]


def generate_patient_data(n_patients: int = 1000, save: bool = True) -> pd.DataFrame:
    """
    Generate synthetic patient records.

    Args:
        n_patients: Number of patient records to generate.
        save: Whether to save the CSV to DATA_DIR.

    Returns:
        DataFrame of synthetic patient records.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    patient_ids = [f"P{str(i).zfill(5)}" for i in range(1, n_patients + 1)]
    ages        = rng.integers(18, 90, size=n_patients)
    genders     = rng.choice(["Male", "Female", "Other"], size=n_patients, p=[0.49, 0.49, 0.02])

    # Correlated vitals: older patients skew higher BP/cholesterol
    age_factor      = (ages - 18) / 72  # 0..1
    blood_pressure  = (90 + age_factor * 60 + rng.normal(0, 10, n_patients)).clip(60, 200).astype(int)
    heart_rate      = rng.integers(50, 120, size=n_patients)
    glucose_level   = (70 + age_factor * 80 + rng.normal(0, 15, n_patients)).clip(50, 300).astype(int)
    cholesterol     = (150 + age_factor * 100 + rng.normal(0, 20, n_patients)).clip(100, 400).astype(int)

    # Multi-symptom strings (1-3 symptoms per patient)
    symptoms = [
        "|".join(rng.choice(SYMPTOMS_POOL, size=rng.integers(1, 4), replace=False).tolist())
        for _ in range(n_patients)
    ]

    # Medical history (0-2 conditions)
    medical_history = [
        "|".join(rng.choice(HISTORY_POOL, size=rng.integers(1, 3), replace=False).tolist())
        for _ in range(n_patients)
    ]

    # Disease label: higher probability for high-risk vitals
    risk_score = (
        (blood_pressure > 140).astype(float) * 0.3 +
        (glucose_level  > 126).astype(float) * 0.3 +
        (cholesterol    > 240).astype(float) * 0.2 +
        age_factor * 0.2
    )
    diagnosis = (rng.random(n_patients) < risk_score).astype(int)

    # Introduce ~5% missing values in non-critical fields
    for col_arr in [blood_pressure, heart_rate, glucose_level, cholesterol]:
        mask = rng.random(n_patients) < 0.05
        col_arr = col_arr.astype(float)
        col_arr[mask] = np.nan

    df = pd.DataFrame({
        "patient_id":      patient_ids,
        "age":             ages,
        "gender":          genders,
        "blood_pressure":  blood_pressure.astype(float),
        "heart_rate":      heart_rate.astype(float),
        "glucose_level":   glucose_level.astype(float),
        "cholesterol":     cholesterol.astype(float),
        "symptoms":        symptoms,
        "medical_history": medical_history,
        "diagnosis":       diagnosis,
    })

    if save:
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, "patients.csv")
        df.to_csv(path, index=False)
        print(f"[DataGenerator] Saved {n_patients} records to {path}")

    return df


if __name__ == "__main__":
    generate_patient_data(n_patients=1000)
