"""Unit tests for LIME utilities using synthetic tabular classification data."""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from explainable_ai.lime_explainer import (
    create_lime_tabular_explainer,
    explain_instance_lime,
    extract_lime_weights,
    make_dataframe_predict_fn,
    select_class_examples,
)
from explainable_ai.model_training import train_gradient_boosting_classifier


def test_lime_pipeline_and_predict_fn():
    X_arr, y_arr = make_classification(
        n_samples=100, n_features=5, n_informative=3, random_state=42
    )
    cols = [f"f_{i}" for i in range(5)]
    X = pd.DataFrame(X_arr, columns=cols)
    y = pd.Series(y_arr)

    model = train_gradient_boosting_classifier(
        X.iloc[:75], y.iloc[:75], n_estimators=20, random_state=42
    )
    predict_fn = make_dataframe_predict_fn(model, cols)

    probs = predict_fn(X.iloc[75:80].values)
    assert probs.shape == (5, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    explainer = create_lime_tabular_explainer(
        X_train=X.iloc[:75],
        feature_names=cols,
        class_names=["Class 0", "Class 1"],
        random_state=42,
    )
    exp = explain_instance_lime(
        explainer,
        X.iloc[75],
        predict_fn=predict_fn,
        num_features=5,
        num_samples=200,
        labels=(0, 1),
    )
    weights = extract_lime_weights(exp, label=1)
    assert len(weights) == 5
    assert all(isinstance(cond, str) and isinstance(w, float) for cond, w in weights)


def test_select_class_examples_programmatic():
    y_true = np.array([1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1, 1])
    selected = select_class_examples(y_true, y_pred=y_pred, prefer_correct=True)
    assert selected[0] == 2  # first correctly predicted class 0
    assert selected[1] == 1  # first correctly predicted class 1
