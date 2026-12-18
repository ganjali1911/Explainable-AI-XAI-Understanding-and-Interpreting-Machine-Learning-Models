"""Partial Dependence Plot (PDP) and Individual Conditional Expectation (ICE) utilities."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence


def validate_feature_names(
    X: pd.DataFrame,
    features: Sequence[str],
) -> list[str]:
    """Verify all requested feature names exist in the feature DataFrame."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame with named columns, got {type(X).__name__}")
    missing = [name for name in features if name not in X.columns]
    if missing:
        raise ValueError(f"Requested features not found in DataFrame columns: {missing}")
    return list(features)


def compute_1d_pdp(
    model,
    X: pd.DataFrame,
    feature_name: str,
    grid_resolution: int = 50,
) -> dict[str, Any]:
    """Compute 1D partial dependence grid values and average predictions for a named feature."""
    validate_feature_names(X, [feature_name])
    result = partial_dependence(
        model,
        X,
        features=[feature_name],
        grid_resolution=grid_resolution,
        kind="average",
        method="brute",
    )
    grid_values = np.asarray(result["grid_values"][0], dtype=float)
    avg_preds = np.asarray(result["average"][0], dtype=float)
    return {
        "feature": feature_name,
        "grid_values": grid_values,
        "average": avg_preds,
    }


def compute_2d_pdp(
    model,
    X: pd.DataFrame,
    feature_pair: tuple[str, str],
    grid_resolution: int = 25,
) -> dict[str, Any]:
    """Compute 2D partial dependence interaction surface for two named features."""
    if len(feature_pair) != 2:
        raise ValueError(f"Expected exactly 2 feature names, got {feature_pair}")
    validate_feature_names(X, list(feature_pair))
    result = partial_dependence(
        model,
        X,
        features=list(feature_pair),
        grid_resolution=grid_resolution,
        kind="average",
        method="brute",
    )
    return {
        "features": feature_pair,
        "grid_x": np.asarray(result["grid_values"][0], dtype=float),
        "grid_y": np.asarray(result["grid_values"][1], dtype=float),
        "average": np.asarray(result["average"][0], dtype=float),
    }


def compute_ice(
    model,
    X: pd.DataFrame,
    feature_name: str,
    grid_resolution: int = 50,
    max_samples: int = 200,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute Individual Conditional Expectation (ICE) curves and their PDP average."""
    validate_feature_names(X, [feature_name])
    if max_samples < len(X):
        X_sub = X.sample(n=max_samples, random_state=random_state)
    else:
        X_sub = X

    result = partial_dependence(
        model,
        X_sub,
        features=[feature_name],
        grid_resolution=grid_resolution,
        kind="both",
    )
    return {
        "feature": feature_name,
        "grid_values": np.asarray(result["grid_values"][0], dtype=float),
        "average": np.asarray(result["average"][0], dtype=float),
        "individual": np.asarray(result["individual"][0], dtype=float),
    }
