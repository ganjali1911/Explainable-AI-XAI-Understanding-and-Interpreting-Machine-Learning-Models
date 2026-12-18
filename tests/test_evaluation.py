"""Unit tests for evaluation metrics and comparison utilities."""

import numpy as np
import pytest

from explainable_ai.evaluation import (
    build_xai_comparison_table,
    evaluate_classification,
    evaluate_regression,
    format_metrics_summary,
)


def test_evaluate_classification_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    metrics = evaluate_classification(y_true, y_pred, class_names=["neg", "pos"])

    assert pytest.approx(metrics["accuracy"]) == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert "neg" in metrics["classification_report"]
    assert "ACC" in format_metrics_summary(metrics).upper()


def test_evaluate_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.5, 2.5])
    metrics = evaluate_regression(y_true, y_pred)

    assert pytest.approx(metrics["mae"]) == 1.0 / 3.0
    assert pytest.approx(metrics["mse"]) == (0.25 + 0.25) / 3.0
    assert pytest.approx(metrics["rmse"]) == np.sqrt((0.25 + 0.25) / 3.0)
    assert metrics["r2"] > 0.7


def test_build_xai_comparison_table():
    df = build_xai_comparison_table()
    assert list(df["Method"]) == ["SHAP", "LIME", "PDP", "ICE", "Grad-CAM"]
    assert "Scope" in df.columns
