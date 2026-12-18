"""Preprocessing, data splitting, encoding, and image transformation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


@dataclass
class TitanicPreprocessedData:
    """Container holding leak-free preprocessed Titanic splits and LIME metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]
    categorical_indices: list[int]
    categorical_names: dict[int, list[str]]
    categorical_mappings: dict[str, dict[str, int]]


def split_tabular_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into reproducible train and test sets."""
    stratify_target = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )
    return X_train, X_test, y_train, y_test


def prepare_titanic_data(
    raw_df: pd.DataFrame,
    features: Sequence[str] = ("pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"),
    target: str = "survived",
    test_size: float = 0.2,
    random_state: int = 42,
) -> TitanicPreprocessedData:
    """Split Titanic data first, then fit imputation and encoding strictly on the training split.

    Why split before imputing/encoding?
    Fitting median age or mode embarked on the combined dataset leaks test-set statistics into
    training. Keeping the numerical/categorical encoding consistent also ensures LIME receives
    valid integer codes for categorical features (`sex`, `embarked`, and 0-indexed `pclass`).
    """
    feature_list = list(features)
    required = feature_list + [target]
    missing = [col for col in required if col not in raw_df.columns]
    if missing:
        raise ValueError(f"Titanic DataFrame missing required columns: {missing}")

    working = raw_df[required].dropna(subset=[target]).copy()
    X = working[feature_list].copy()
    y = working[target].astype(int).copy()

    X_train_raw, X_test_raw, y_train, y_test = split_tabular_data(
        X, y, test_size=test_size, random_state=random_state, stratify=True
    )

    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()

    numeric_cols = [c for c in feature_list if c in ("age", "sibsp", "parch", "fare")]
    nominal_cols = [c for c in feature_list if c in ("sex", "embarked")]

    # Impute numerical features using training medians
    if numeric_cols:
        num_imputer = SimpleImputer(strategy="median")
        X_train[numeric_cols] = num_imputer.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = num_imputer.transform(X_test[numeric_cols])

    categorical_indices: list[int] = []
    categorical_names: dict[int, list[str]] = {}
    categorical_mappings: dict[str, dict[str, int]] = {}

    # Encode pclass as 0-indexed categories (0='1st', 1='2nd', 2='3rd') for LIME compatibility
    if "pclass" in feature_list:
        pclass_imputer = SimpleImputer(strategy="most_frequent")
        X_train[["pclass"]] = pclass_imputer.fit_transform(X_train[["pclass"]])
        X_test[["pclass"]] = pclass_imputer.transform(X_test[["pclass"]])

        pclass_encoder = OrdinalEncoder(categories=[[1, 2, 3]], dtype=int)
        X_train[["pclass"]] = pclass_encoder.fit_transform(X_train[["pclass"]])
        X_test[["pclass"]] = pclass_encoder.transform(X_test[["pclass"]])

        idx = feature_list.index("pclass")
        categorical_indices.append(idx)
        categorical_names[idx] = ["1st Class", "2nd Class", "3rd Class"]
        categorical_mappings["pclass"] = {"1st Class": 0, "2nd Class": 1, "3rd Class": 2}

    # Impute and ordinal-encode nominal text columns ('sex', 'embarked')
    if nominal_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_train[nominal_cols] = cat_imputer.fit_transform(X_train[nominal_cols])
        X_test[nominal_cols] = cat_imputer.transform(X_test[nominal_cols])

        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=int)
        X_train[nominal_cols] = encoder.fit_transform(X_train[nominal_cols])
        X_test[nominal_cols] = encoder.transform(X_test[nominal_cols])

        for col_i, col in enumerate(nominal_cols):
            idx = feature_list.index(col)
            cats = [str(v) for v in encoder.categories_[col_i]]
            categorical_indices.append(idx)
            categorical_names[idx] = cats
            categorical_mappings[col] = {name: code for code, name in enumerate(cats)}

    # Preserve deterministic column order
    X_train = X_train[feature_list].reset_index(drop=True)
    X_test = X_test[feature_list].reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    return TitanicPreprocessedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_list,
        categorical_indices=sorted(categorical_indices),
        categorical_names=categorical_names,
        categorical_mappings=categorical_mappings,
    )


def get_cifar10_transforms(
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    train: bool = False,
):
    """Build torchvision transforms for CIFAR-10 training or evaluation."""
    from torchvision import transforms

    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def denormalize_image_tensor(
    tensor,
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
) -> np.ndarray:
    """Convert a normalized (C, H, W) tensor into a displayable (H, W, C) float array in [0, 1]."""
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.transpose(arr, (1, 2, 0))
    arr = arr * np.asarray(std, dtype=np.float32) + np.asarray(mean, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)
