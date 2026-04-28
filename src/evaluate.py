"""
evaluate.py — Model evaluation suite.

Metrics:
  Classification : accuracy, precision, recall, F1, ROC-AUC, confusion matrix
  Feature importance : RF / XGBoost permutation importance
  Plots (Plotly)    : confusion matrix heatmap, ROC curve, feature importance bar

Usage:
    from src.evaluate import full_evaluation
    report = full_evaluation(model, X_test, y_test, feature_cols)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import cfg
from src.utils import get_logger

logger = get_logger(__name__)


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    """
    Compute standard binary classification metrics.

    Args:
        y_true : Ground-truth labels (0/1)
        y_pred : Predicted labels (0/1)
        y_prob : Predicted probabilities for the positive class (optional)

    Returns:
        Dict of metric name → value.
    """
    metrics: dict[str, Any] = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "support":   int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "predicted_positive_rate": float(y_pred.mean()),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["roc_auc"] = float("nan")

    logger.info(
        "Metrics → acc=%.4f  precision=%.4f  recall=%.4f  f1=%.4f%s",
        metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"],
        f"  auc={metrics['roc_auc']:.4f}" if "roc_auc" in metrics else "",
    )
    return metrics


def print_classification_report(y_true, y_pred, model_name: str = "") -> str:
    """Print and return sklearn's classification report."""
    report = classification_report(y_true, y_pred, target_names=["Down (0)", "Up (1)"])
    logger.info("\n%s Classification Report:\n%s", model_name, report)
    return report


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Path | None = None,
) -> go.Figure:
    """Plotly confusion-matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Down (0)", "Up (1)"]

    fig = go.Figure(go.Heatmap(
        z=cm,
        x=[f"Pred {l}" for l in labels],
        y=[f"True {l}" for l in labels],
        text=cm,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True,
    ))
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        template=cfg.chart_theme,
        width=500, height=450,
    )

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Confusion matrix saved → %s", save_path)

    return fig


# ── ROC curve ─────────────────────────────────────────────────────────────────

def plot_roc_curve(
    results_dict: dict[str, dict],
    save_path: Path | None = None,
) -> go.Figure:
    """
    Plot ROC curves for multiple models on one chart.

    Args:
        results_dict: {model_name: {"y_test": ..., "y_prob": ...}}
    """
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                  line=dict(color="grey", dash="dash"))

    for name, r in results_dict.items():
        y_true = r.get("y_test")
        y_prob = r.get("y_prob")
        if y_true is None or y_prob is None:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = roc_auc_score(y_true, y_prob)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"{name} (AUC={auc:.3f})"))
        except Exception:
            pass

    fig.update_layout(
        title="ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=cfg.chart_theme,
        width=650, height=500,
    )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))

    return fig


# ── Feature importance ────────────────────────────────────────────────────────

def get_feature_importance(model, feature_cols: list[str]) -> pd.DataFrame:
    """
    Extract feature importances from RF or XGBoost models.

    Returns a DataFrame sorted by importance descending.
    """
    # Unwrap sklearn Pipeline
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("model", model)

    importances = None
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_[0])

    if importances is None:
        logger.warning("Model does not expose feature importances.")
        return pd.DataFrame()

    imp_df = pd.DataFrame({
        "feature":    feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp_df


def plot_feature_importance(
    imp_df: pd.DataFrame,
    top_n: int = 20,
    model_name: str = "Model",
    save_path: Path | None = None,
) -> go.Figure:
    """Bar chart of top-N feature importances."""
    top = imp_df.head(top_n).sort_values("importance")

    fig = go.Figure(go.Bar(
        x=top["importance"],
        y=top["feature"],
        orientation="h",
        marker_color="steelblue",
    ))
    fig.update_layout(
        title=f"Top {top_n} Feature Importances — {model_name}",
        xaxis_title="Importance",
        template=cfg.chart_theme,
        height=max(400, top_n * 22),
        width=750,
    )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))

    return fig


# ── Full evaluation runner ────────────────────────────────────────────────────

def full_evaluation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_cols: list[str],
    model_name: str = "Model",
    save_dir: Path | None = None,
) -> dict:
    """
    Run complete evaluation: metrics + plots.

    Returns a dict with all metrics and Plotly figures.
    """
    save_dir = save_dir or cfg.reports_dir
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("model"), "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_prob)
    report  = print_classification_report(y_test, y_pred, model_name)

    cm_fig  = plot_confusion_matrix(y_test, y_pred, model_name,
                                    save_path=Path(save_dir) / f"{model_name}_cm.html")
    imp_df  = get_feature_importance(model, feature_cols)
    imp_fig = None
    if not imp_df.empty:
        imp_fig = plot_feature_importance(imp_df, model_name=model_name,
                                          save_path=Path(save_dir) / f"{model_name}_importance.html")

    return {
        "metrics":         metrics,
        "report":          report,
        "y_pred":          y_pred,
        "y_prob":          y_prob,
        "confusion_fig":   cm_fig,
        "importance_df":   imp_df,
        "importance_fig":  imp_fig,
    }
