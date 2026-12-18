"""Unit tests for data_loader module (offline-safe)."""

import pandas as pd
import pytest

from explainable_ai.data_loader import (
    load_breast_cancer_data,
    load_titanic_data,
    validate_dataframe,
)


def test_validate_dataframe_success():
    df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    report = validate_dataframe(df, required_columns=["a", "b"], allow_missing=False)
    assert report["n_rows"] == 2
    assert report["n_cols"] == 2
    assert report["total_missing"] == 0


def test_validate_dataframe_rejects_empty_and_missing_cols():
    with pytest.raises(ValueError, match="empty"):
        validate_dataframe(pd.DataFrame())

    df = pd.DataFrame({"a": [1, None]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataframe(df, required_columns=["a", "b"])
    with pytest.raises(ValueError, match="Unexpected missing values"):
        validate_dataframe(df, required_columns=["a"], allow_missing=False)


def test_load_breast_cancer_data():
    bundle = load_breast_cancer_data()
    assert bundle.X.shape == (569, 30)
    assert len(bundle.y) == 569
    assert bundle.class_names == ("malignant", "benign")
    assert bundle.target_name == "target"


def test_load_titanic_data_from_local_csv(tmp_path):
    csv_path = tmp_path / "titanic_sample.csv"
    sample = pd.DataFrame(
        {
            "survived": [0, 1, 1],
            "pclass": [3, 1, 2],
            "sex": ["male", "female", "female"],
            "age": [22.0, 38.0, None],
            "sibsp": [1, 1, 0],
            "parch": [0, 0, 0],
            "fare": [7.25, 71.28, 13.0],
            "embarked": ["S", "C", "S"],
        }
    )
    sample.to_csv(csv_path, index=False)

    loaded = load_titanic_data(local_path=csv_path)
    assert loaded.shape == (3, 8)
    assert set(["survived", "pclass", "sex"]).issubset(loaded.columns)
