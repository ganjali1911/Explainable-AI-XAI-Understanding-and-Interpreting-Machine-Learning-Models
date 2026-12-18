"""Unit tests for preprocessing module."""

import numpy as np
import pandas as pd
import torch

from explainable_ai.preprocessing import (
    denormalize_image_tensor,
    prepare_titanic_data,
    split_tabular_data,
)


def _make_synthetic_titanic(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "survived": ([0, 1] * (n // 2))[:n],
            "pclass": rng.choice([1, 2, 3], size=n),
            "sex": rng.choice(["male", "female"], size=n),
            "age": [None if i % 5 == 0 else float(20 + i) for i in range(n)],
            "sibsp": rng.integers(0, 3, size=n),
            "parch": rng.integers(0, 2, size=n),
            "fare": rng.uniform(7.0, 100.0, size=n),
            "embarked": [None if i == 0 else rng.choice(["C", "Q", "S"]) for i in range(n)],
        }
    )


def test_split_tabular_data_stratified():
    X = pd.DataFrame({"f1": np.arange(40), "f2": np.arange(40) * 2})
    y = pd.Series([0] * 20 + [1] * 20)
    X_train, X_test, y_train, y_test = split_tabular_data(
        X, y, test_size=0.25, random_state=42, stratify=True
    )
    assert len(X_train) == 30
    assert len(X_test) == 10
    assert y_test.sum() == 5


def test_prepare_titanic_data_handles_missing_and_encoding():
    raw_df = _make_synthetic_titanic(40)
    prep = prepare_titanic_data(raw_df, test_size=0.25, random_state=42)

    assert prep.X_train.isna().sum().sum() == 0
    assert prep.X_test.isna().sum().sum() == 0
    assert list(prep.X_train.columns) == prep.feature_names
    assert list(prep.X_test.columns) == prep.feature_names
    # pclass, sex, embarked should all be registered as categorical indices
    assert len(prep.categorical_indices) == 3
    assert set(prep.X_train["pclass"].unique()).issubset({0, 1, 2})
    assert set(prep.X_train["sex"].unique()).issubset({0, 1})


def test_denormalize_image_tensor_range():
    mean = (0.5, 0.5, 0.5)
    std = (0.25, 0.25, 0.25)
    tensor = torch.zeros(3, 8, 8)
    img = denormalize_image_tensor(tensor, mean=mean, std=std)
    assert img.shape == (8, 8, 3)
    assert np.allclose(img, 0.5)
    assert img.min() >= 0.0 and img.max() <= 1.0
