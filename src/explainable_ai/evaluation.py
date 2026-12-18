"""Model evaluation and XAI method comparison utilities."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def evaluate_classification(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute standard classification metrics, confusion matrix, and classification report."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    unique_labels = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    is_binary = len(unique_labels) <= 2

    average_mode = "binary" if is_binary else "weighted"
    target_names = list(class_names) if class_names is not None else None

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_weighted": float(
            precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        "precision": float(
            precision_score(y_true_arr, y_pred_arr, average=average_mode, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true_arr, y_pred_arr, average=average_mode, zero_division=0)
        ),
        "f1": float(f1_score(y_true_arr, y_pred_arr, average=average_mode, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr).tolist(),
        "classification_report": classification_report(
            y_true_arr,
            y_pred_arr,
            target_names=target_names,
            zero_division=0,
        ),
    }
    return metrics


def evaluate_regression(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R^2 regression metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def format_metrics_summary(metrics: dict[str, Any]) -> str:
    """Create a readable single-block summary string from evaluation metrics."""
    lines: list[str] = []
    for key in ("accuracy", "precision", "recall", "f1", "mae", "rmse", "r2"):
        if key in metrics:
            lines.append(f"{key.upper()}: {metrics[key]:.4f}")
    return " | ".join(lines)


def build_xai_comparison_table() -> pd.DataFrame:
    """Return a structured comparison table of all five XAI methods demonstrated."""
    rows = [
        {
            "Method": "SHAP",
            "Scope": "Global & Local",
            "Model Compatibility": "Model-agnostic (KernelSHAP) / Model-specific fast variants (TreeSHAP)",
            "Supported Data": "Tabular, Text, Images",
            "Primary Output": "Additive Shapley feature attributions (summary, waterfall, force)",
            "Key Strength": "Strong game-theoretic guarantees (local accuracy & consistency)",
            "Key Limitation": "Exact computation is expensive; correlated features split credit",
        },
        {
            "Method": "LIME",
            "Scope": "Local",
            "Model Compatibility": "Model-agnostic",
            "Supported Data": "Tabular, Text, Images",
            "Primary Output": "Local sparse linear surrogate weights per prediction",
            "Key Strength": "Fast, intuitive per-instance explanations for any black box",
            "Key Limitation": "Random perturbation sampling can cause instability across runs",
        },
        {
            "Method": "PDP",
            "Scope": "Global",
            "Model Compatibility": "Model-agnostic",
            "Supported Data": "Tabular",
            "Primary Output": "Marginal average prediction curve across 1 or 2 features",
            "Key Strength": "Clear global view of monotonic or non-linear feature trends",
            "Key Limitation": "Averages can hide subgroup effects; assumes feature independence",
        },
        {
            "Method": "ICE",
            "Scope": "Global (per-instance curves)",
            "Model Compatibility": "Model-agnostic",
            "Supported Data": "Tabular",
            "Primary Output": "Per-sample conditional expectation curves alongside PDP",
            "Key Strength": "Exposes heterogeneous subgroup effects hidden by PDP averages",
            "Key Limitation": "Plots become cluttered on large datasets; inherits independence assumption",
        },
        {
            "Method": "Grad-CAM",
            "Scope": "Local",
            "Model Compatibility": "Model-specific (CNNs with spatial conv layers)",
            "Supported Data": "Images (spatial grids)",
            "Primary Output": "Class-discriminative spatial heat map overlaid on input image",
            "Key Strength": "Directly localizes image regions driving CNN class scores",
            "Key Limitation": "Coarse spatial resolution; indicates influence, not causal proof",
        },
    ]
    return pd.DataFrame(rows)
