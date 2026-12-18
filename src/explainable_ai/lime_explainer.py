"""LIME (Local Interpretable Model-Agnostic Explanations) utilities."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd


def make_dataframe_predict_fn(
    model,
    feature_names: Sequence[str],
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap `model.predict_proba` so NumPy perturbations from LIME keep DataFrame feature names."""
    columns = list(feature_names)

    def _predict_fn(inputs: np.ndarray) -> np.ndarray:
        arr = np.asarray(inputs)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        df = pd.DataFrame(arr, columns=columns)
        return model.predict_proba(df)

    return _predict_fn


def create_lime_tabular_explainer(
    X_train: pd.DataFrame | np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    categorical_features: Sequence[int] | None = None,
    categorical_names: dict[int, list[str]] | None = None,
    random_state: int = 42,
):
    """Instantiate a reproducible LimeTabularExplainer using training-set statistics."""
    import lime.lime_tabular

    train_arr = np.asarray(X_train, dtype=float)
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=train_arr,
        feature_names=list(feature_names),
        class_names=list(class_names),
        categorical_features=list(categorical_features) if categorical_features else None,
        categorical_names=categorical_names,
        mode="classification",
        discretize_continuous=True,
        random_state=random_state,
    )


def select_class_examples(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray | None = None,
    prefer_correct: bool = True,
) -> dict[int, int]:
    """Programmatically select one representative test index for class 0 and class 1."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred) if y_pred is not None else None
    selected: dict[int, int] = {}

    for cls in (0, 1):
        if y_pred_arr is not None and prefer_correct:
            matches = np.where((y_true_arr == cls) & (y_pred_arr == cls))[0]
            if len(matches) > 0:
                selected[cls] = int(matches[0])
                continue
        fallback = np.where(y_true_arr == cls)[0]
        if len(fallback) == 0:
            raise ValueError(f"No samples found with true class {cls}.")
        selected[cls] = int(fallback[0])

    return selected


def explain_instance_lime(
    explainer,
    instance_row: pd.Series | np.ndarray,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    num_features: int = 7,
    num_samples: int = 2000,
    labels: tuple[int, ...] = (0, 1),
):
    """Generate a LIME explanation for a single test instance."""
    row_arr = np.asarray(instance_row, dtype=float)
    if row_arr.ndim != 1:
        row_arr = row_arr.ravel()
    return explainer.explain_instance(
        data_row=row_arr,
        predict_fn=predict_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=labels,
    )


def extract_lime_weights(explanation, label: int = 1) -> list[tuple[str, float]]:
    """Return ordered `(feature_condition, weight)` pairs for the specified class label."""
    return [(str(cond), float(weight)) for cond, weight in explanation.as_list(label=label)]
