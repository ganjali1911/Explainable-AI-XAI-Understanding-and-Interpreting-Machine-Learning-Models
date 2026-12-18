"""Unit tests for SHAP utilities using synthetic tabular data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from explainable_ai.model_training import train_random_forest
from explainable_ai.shap_explainer import (
    build_local_explanation,
    compute_global_shap_importance,
    create_shap_tree_explainer,
    extract_class_shap_values,
    verify_local_accuracy,
)


def test_extract_class_shap_values_handles_list_and_3d():
    sv_list = [np.ones((5, 3)) * 0.1, np.ones((5, 3)) * 0.2]
    exp_val = np.array([0.4, 0.6])
    sv, base = extract_class_shap_values(sv_list, exp_val, class_index=1)
    assert sv.shape == (5, 3)
    assert np.allclose(sv, 0.2)
    assert pytest.approx(base) == 0.6

    sv_3d = np.zeros((5, 3, 2))
    sv_3d[:, :, 1] = -0.3
    sv2, base2 = extract_class_shap_values(sv_3d, exp_val, class_index=1)
    assert sv2.shape == (5, 3)
    assert np.allclose(sv2, -0.3)
    assert pytest.approx(base2) == 0.6


def test_shap_tree_explainer_synthetic_binary_classification():
    X_arr, y_arr = make_classification(
        n_samples=80, n_features=6, n_informative=4, random_state=42
    )
    cols = [f"feat_{i}" for i in range(6)]
    X = pd.DataFrame(X_arr, columns=cols)
    y = pd.Series(y_arr)

    model = train_random_forest(X.iloc[:60], y.iloc[:60], n_estimators=20, random_state=42)
    explainer = create_shap_tree_explainer(model)
    X_test = X.iloc[60:]
    raw_sv = explainer.shap_values(X_test)

    sv, base = extract_class_shap_values(raw_sv, explainer.expected_value, class_index=1)
    assert sv.shape == X_test.shape

    imp = compute_global_shap_importance(sv, cols)
    assert list(imp.columns) == ["feature", "mean_abs_shap"]
    assert len(imp) == 6
    assert imp["mean_abs_shap"].is_monotonic_decreasing

    proba = model.predict_proba(X_test.iloc[[0]])[0, 1]
    check = verify_local_accuracy(sv[0], base, proba, atol=1e-3)
    assert check["within_tolerance"] is True

    exp = build_local_explanation(sv[0], base, X_test.iloc[0], cols)
    assert len(exp.values) == 6
