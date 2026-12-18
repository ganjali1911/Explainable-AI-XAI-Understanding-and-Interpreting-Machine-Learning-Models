"""SHAP (SHapley Additive Explanations) utilities."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def create_shap_tree_explainer(model):
    """Create a SHAP TreeExplainer for tree-based scikit-learn models."""
    import shap

    return shap.TreeExplainer(model)


def extract_class_shap_values(
    shap_values: Any,
    expected_value: Any,
    class_index: int = 1,
) -> tuple[np.ndarray, float]:
    """Extract 2D SHAP values (n_samples, n_features) and scalar base value for a target class.

    Handles both legacy SHAP list outputs (`[class0_arr, class1_arr]`) and modern SHAP
    3D NumPy arrays (`(n_samples, n_features, n_classes)`) or `shap.Explanation` objects.
    """
    if hasattr(shap_values, "values") and hasattr(shap_values, "base_values"):
        raw_vals = np.asarray(shap_values.values)
        raw_base = np.asarray(shap_values.base_values)
    else:
        raw_vals = shap_values
        raw_base = expected_value

    if isinstance(raw_vals, list):
        if class_index < 0 or class_index >= len(raw_vals):
            raise IndexError(
                f"class_index={class_index} out of bounds for {len(raw_vals)} SHAP classes."
            )
        sv = np.asarray(raw_vals[class_index], dtype=float)
    else:
        arr = np.asarray(raw_vals, dtype=float)
        if arr.ndim == 2:
            sv = arr
        elif arr.ndim == 3:
            if class_index < 0 or class_index >= arr.shape[2]:
                raise IndexError(
                    f"class_index={class_index} out of bounds for SHAP shape {arr.shape}."
                )
            sv = arr[:, :, class_index]
        else:
            raise ValueError(f"Unexpected SHAP values array shape: {arr.shape}")

    base_arr = np.asarray(raw_base, dtype=float)
    if base_arr.ndim == 0:
        base_val = float(base_arr.item())
    elif base_arr.ndim == 1:
        if len(base_arr) == 1:
            base_val = float(base_arr[0])
        else:
            if class_index < 0 or class_index >= len(base_arr):
                raise IndexError(
                    f"class_index={class_index} out of bounds for expected_value shape {base_arr.shape}."
                )
            base_val = float(base_arr[class_index])
    elif base_arr.ndim == 2:
        # Per-sample base values with shape (n_samples, n_classes)
        base_val = float(base_arr[0, class_index])
    else:
        raise ValueError(f"Unexpected expected_value shape: {base_arr.shape}")

    return sv, base_val


def compute_global_shap_importance(
    sv: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Compute mean absolute SHAP values per feature sorted in descending order."""
    if sv.ndim != 2:
        raise ValueError(f"Expected 2D SHAP matrix, got shape {sv.shape}")
    if sv.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: SHAP has {sv.shape[1]} columns, "
            f"but {len(feature_names)} feature names were provided."
        )

    mean_abs = np.mean(np.abs(sv), axis=0)
    df = pd.DataFrame(
        {
            "feature": list(feature_names),
            "mean_abs_shap": mean_abs,
        }
    )
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def build_local_explanation(
    sv_row: np.ndarray,
    base_value: float,
    feature_values: pd.Series | np.ndarray,
    feature_names: Sequence[str],
):
    """Build a `shap.Explanation` object for a single sample's waterfall/force plots."""
    import shap

    values_arr = np.asarray(sv_row, dtype=float)
    data_arr = np.asarray(feature_values, dtype=float)
    if values_arr.shape != (len(feature_names),):
        raise ValueError(
            f"Expected 1D SHAP vector of length {len(feature_names)}, got {values_arr.shape}"
        )

    return shap.Explanation(
        values=values_arr,
        base_values=float(base_value),
        data=data_arr,
        feature_names=list(feature_names),
    )


def verify_local_accuracy(
    sv_row: np.ndarray,
    base_value: float,
    model_output: float,
    atol: float = 1e-4,
) -> dict[str, float | bool]:
    """Check SHAP's local accuracy property: base_value + sum(shap_values) == model_output."""
    shap_sum = float(np.sum(sv_row))
    reconstructed = float(base_value) + shap_sum
    abs_error = abs(reconstructed - float(model_output))
    return {
        "base_value": float(base_value),
        "shap_sum": shap_sum,
        "reconstructed_output": reconstructed,
        "model_output": float(model_output),
        "abs_error": abs_error,
        "within_tolerance": bool(abs_error <= atol),
    }
