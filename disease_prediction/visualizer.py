"""
Visualization Module.

Generates:
  1. Feature importance plot
  2. Risk distribution chart (pie + bar)
  3. Key health indicator distributions by risk level
  4. Patient risk segmentation scatter plot
  5. ROC curve comparison
  6. Correlation heatmap of clinical features
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for file output
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc

from config import VIZ_DIR

logger = logging.getLogger(__name__)

# Consistent color palette
RISK_COLORS = {"low": "#2ecc71", "medium": "#f39c12", "high": "#e74c3c"}
sns.set_theme(style="whitegrid", palette="muted")


def _save(fig: plt.Figure, filename: str) -> str:
    os.makedirs(VIZ_DIR, exist_ok=True)
    path = os.path.join(VIZ_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved visualization: {path}")
    return path


# ---------------------------------------------------------------------------
# 1. Feature importance
# ---------------------------------------------------------------------------

def plot_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 20,
    model_name: str = "model",
) -> str:
    """Bar chart of top-N feature importances."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        logger.warning("Model has no feature importances to plot.")
        return ""

    series = (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(series.index[::-1], series.values[::-1], color="#3498db", edgecolor="white")
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontsize=14, fontweight="bold")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    fig.tight_layout()
    return _save(fig, f"feature_importance_{model_name}.png")


# ---------------------------------------------------------------------------
# 2. Risk distribution
# ---------------------------------------------------------------------------

def plot_risk_distribution(result_df: pd.DataFrame) -> str:
    """Side-by-side pie and bar chart of risk tier distribution."""
    counts = result_df["risk_level"].value_counts().reindex(["low", "medium", "high"], fill_value=0)
    colors = [RISK_COLORS[k] for k in counts.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie
    wedges, texts, autotexts = ax1.pie(
        counts.values, labels=counts.index, colors=colors,
        autopct="%1.1f%%", startangle=140, pctdistance=0.8,
    )
    for at in autotexts:
        at.set_fontsize(11)
    ax1.set_title("Risk Tier Distribution", fontsize=13, fontweight="bold")

    # Bar
    bars = ax2.bar(counts.index, counts.values, color=colors, edgecolor="white", width=0.5)
    ax2.set_xlabel("Risk Level", fontsize=12)
    ax2.set_ylabel("Patient Count", fontsize=12)
    ax2.set_title("Patient Count by Risk Tier", fontsize=13, fontweight="bold")
    ax2.bar_label(bars, padding=3, fontsize=11)

    fig.suptitle("Patient Risk Segmentation Overview", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, "risk_distribution.png")


# ---------------------------------------------------------------------------
# 3. Health indicator distributions by risk level
# ---------------------------------------------------------------------------

def plot_health_indicators(result_df: pd.DataFrame, df_raw: pd.DataFrame) -> str:
    """Box plots of key vitals split by risk level."""
    merged = result_df[["patient_id", "risk_level"]].merge(df_raw, on="patient_id", how="left")
    indicators = ["blood_pressure", "heart_rate", "glucose_level", "cholesterol", "age"]
    indicators = [c for c in indicators if c in merged.columns]

    n = len(indicators)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]

    order = ["low", "medium", "high"]
    palette = {k: v for k, v in RISK_COLORS.items()}

    for ax, col in zip(axes, indicators):
        sns.boxplot(
            data=merged, x="risk_level", y=col,
            order=order, hue="risk_level", palette=palette,
            legend=False, ax=ax,
            linewidth=1.2, fliersize=3,
        )
        ax.set_title(col.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col.replace("_", " ").title(), fontsize=9)

    fig.suptitle("Key Health Indicators by Risk Level", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "health_indicators_by_risk.png")


# ---------------------------------------------------------------------------
# 4. Patient risk scatter (glucose vs blood pressure, colored by risk)
# ---------------------------------------------------------------------------

def plot_risk_scatter(result_df: pd.DataFrame, df_raw: pd.DataFrame) -> str:
    """Scatter plot: glucose vs blood pressure, colored by risk tier."""
    merged = result_df[["patient_id", "risk_level", "disease_risk"]].merge(
        df_raw[["patient_id", "glucose_level", "blood_pressure"]], on="patient_id", how="left"
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    for level in ["low", "medium", "high"]:
        subset = merged[merged["risk_level"] == level]
        ax.scatter(
            subset["glucose_level"], subset["blood_pressure"],
            c=RISK_COLORS[level], label=level.capitalize(),
            alpha=0.6, s=30, edgecolors="none",
        )

    ax.set_xlabel("Glucose Level (mg/dL)", fontsize=12)
    ax.set_ylabel("Blood Pressure (mmHg)", fontsize=12)
    ax.set_title("Patient Risk Segmentation: Glucose vs Blood Pressure", fontsize=13, fontweight="bold")
    ax.legend(title="Risk Level", fontsize=10)
    fig.tight_layout()
    return _save(fig, "risk_scatter.png")


# ---------------------------------------------------------------------------
# 5. ROC curve comparison
# ---------------------------------------------------------------------------

def plot_roc_curves(
    fitted_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> str:
    """Overlay ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors  = ["#3498db", "#e67e22", "#9b59b6", "#1abc9c"]

    for (name, model), color in zip(fitted_models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    return _save(fig, "roc_curves.png")


# ---------------------------------------------------------------------------
# 6. Correlation heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(df_raw: pd.DataFrame) -> str:
    """Heatmap of correlations among numerical clinical features."""
    num_cols = ["age", "blood_pressure", "heart_rate", "glucose_level", "cholesterol"]
    if "diagnosis" in df_raw.columns:
        num_cols.append("diagnosis")
    num_cols = [c for c in num_cols if c in df_raw.columns]

    corr = df_raw[num_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.5, ax=ax, square=True,
        annot_kws={"size": 10},
    )
    ax.set_title("Clinical Feature Correlation Heatmap", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "correlation_heatmap.png")


# ---------------------------------------------------------------------------
# 7. Model metrics comparison bar chart
# ---------------------------------------------------------------------------

def plot_model_metrics(metrics_df: pd.DataFrame) -> str:
    """Grouped bar chart comparing model evaluation metrics."""
    metric_cols = ["roc_auc", "precision", "recall", "f1_score"]
    metric_cols = [m for m in metric_cols if m in metrics_df.columns]

    n_metrics = len(metric_cols)
    n_models  = len(metrics_df)
    x         = np.arange(n_metrics)          # one group per metric
    width     = 0.7 / n_models                # bar width scales with model count
    colors_list = ["#3498db", "#e67e22", "#9b59b6", "#1abc9c"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (model_name, row) in enumerate(metrics_df.iterrows()):
        vals   = [float(row[m]) for m in metric_cols]
        offset = (i - n_models / 2 + 0.5) * width
        bars   = ax.bar(
            x + offset, vals, width,
            label=model_name,
            color=colors_list[i % len(colors_list)],
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").upper() for m in metric_cols], fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _save(fig, "model_metrics_comparison.png")


# ---------------------------------------------------------------------------
# Run all visualizations
# ---------------------------------------------------------------------------

def generate_all_visualizations(
    fitted_models: dict,
    best_model_name: str,
    feature_names: list[str],
    result_df: pd.DataFrame,
    df_raw: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metrics_df: pd.DataFrame,
) -> list[str]:
    """Generate and save all visualizations. Returns list of saved paths."""
    paths = []
    best_model = fitted_models[best_model_name]

    paths.append(plot_feature_importance(best_model, feature_names, model_name=best_model_name))
    paths.append(plot_risk_distribution(result_df))
    paths.append(plot_health_indicators(result_df, df_raw))
    paths.append(plot_risk_scatter(result_df, df_raw))
    paths.append(plot_roc_curves(fitted_models, X_test, y_test))
    paths.append(plot_correlation_heatmap(df_raw))
    paths.append(plot_model_metrics(metrics_df))

    paths = [p for p in paths if p]  # filter empty strings
    logger.info(f"Generated {len(paths)} visualizations.")
    return paths
