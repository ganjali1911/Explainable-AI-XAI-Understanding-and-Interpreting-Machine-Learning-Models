"""Dataset loading and validation utilities for all four XAI experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.datasets import fetch_california_housing, load_breast_cancer

from config.config import GradCAMConfig, RAW_DATA_DIR
from explainable_ai.preprocessing import get_cifar10_transforms


@dataclass
class DatasetBundle:
    """Structured container for tabular datasets."""

    df: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    target_name: str
    class_names: tuple[str, ...] | None = None
    description: str = ""


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: Sequence[str] | None = None,
    allow_missing: bool = True,
) -> dict[str, Any]:
    """Validate that a DataFrame is non-empty and contains expected columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("Loaded DataFrame is empty.")

    if required_columns is not None:
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    missing_counts = df.isna().sum().to_dict()
    total_missing = int(sum(missing_counts.values()))
    if not allow_missing and total_missing > 0:
        cols_with_na = {k: int(v) for k, v in missing_counts.items() if v > 0}
        raise ValueError(f"Unexpected missing values found: {cols_with_na}")

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "total_missing": total_missing,
        "missing_by_column": {k: int(v) for k, v in missing_counts.items() if v > 0},
    }


def load_breast_cancer_data() -> DatasetBundle:
    """Load and validate the scikit-learn Breast Cancer Wisconsin dataset."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    target_name = "target"
    feature_names = list(bunch.feature_names)
    validate_dataframe(df, required_columns=feature_names + [target_name], allow_missing=False)
    return DatasetBundle(
        df=df,
        X=df[feature_names].copy(),
        y=df[target_name].copy(),
        feature_names=feature_names,
        target_name=target_name,
        class_names=tuple(str(c) for c in bunch.target_names),
        description=bunch.DESCR,
    )


def load_titanic_data(local_path: Path | str | None = None) -> pd.DataFrame:
    """Load the Titanic dataset from a local CSV fallback or seaborn's dataset repository."""
    candidate_paths: list[Path] = []
    if local_path is not None:
        candidate_paths.append(Path(local_path))
    candidate_paths.append(RAW_DATA_DIR / "titanic.csv")

    for path in candidate_paths:
        if path.exists():
            df = pd.read_csv(path)
            validate_dataframe(
                df,
                required_columns=["survived", "pclass", "sex", "age", "sibsp", "parch", "fare"],
            )
            return df

    try:
        import seaborn as sns

        df = sns.load_dataset("titanic")
        validate_dataframe(
            df,
            required_columns=["survived", "pclass", "sex", "age", "sibsp", "parch", "fare"],
        )
        # Cache locally for offline reproducibility
        cache_path = RAW_DATA_DIR / "titanic.csv"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        return df
    except Exception as exc:
        raise RuntimeError(
            "Unable to load the Titanic dataset via seaborn and no local CSV was found at "
            f"'{RAW_DATA_DIR / 'titanic.csv'}'. Connect to the internet for the first run or "
            "place a Titanic CSV file at data/raw/titanic.csv."
        ) from exc


def load_california_housing_data(data_home: Path | str | None = None) -> DatasetBundle:
    """Load and validate the scikit-learn California Housing regression dataset."""
    cache_home = Path(data_home) if data_home is not None else (RAW_DATA_DIR / "sklearn_data")
    cache_home.mkdir(parents=True, exist_ok=True)
    try:
        bunch = fetch_california_housing(data_home=str(cache_home), as_frame=True)
    except Exception as exc:
        raise RuntimeError(
            "Unable to download or load the California Housing dataset. "
            "Ensure internet access is available for the first download or provide a "
            "populated scikit-learn data_home directory."
        ) from exc

    df = bunch.frame.copy()
    feature_names = list(bunch.feature_names)
    target_name = "MedHouseVal"
    validate_dataframe(df, required_columns=feature_names + [target_name], allow_missing=False)
    return DatasetBundle(
        df=df,
        X=df[feature_names].copy(),
        y=df[target_name].copy(),
        feature_names=feature_names,
        target_name=target_name,
        class_names=None,
        description=bunch.DESCR,
    )


def load_cifar10_data(
    data_dir: Path | str | None = None,
    download: bool = True,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    augment_train: bool = True,
):
    """Load CIFAR-10 train and test datasets with consistent normalization."""
    from torchvision.datasets import CIFAR10

    cfg = GradCAMConfig()
    root_dir = Path(data_dir) if data_dir is not None else RAW_DATA_DIR
    root_dir.mkdir(parents=True, exist_ok=True)
    norm_mean = mean if mean is not None else cfg.cifar10_mean
    norm_std = std if std is not None else cfg.cifar10_std

    train_transform = get_cifar10_transforms(mean=norm_mean, std=norm_std, train=augment_train)
    eval_transform = get_cifar10_transforms(mean=norm_mean, std=norm_std, train=False)

    try:
        train_dataset = CIFAR10(root=str(root_dir), train=True, download=download, transform=train_transform)
        test_dataset = CIFAR10(root=str(root_dir), train=False, download=download, transform=eval_transform)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load CIFAR-10 from '{root_dir}'. "
            "Check internet connectivity for initial download (~170 MB) or verify cached files."
        ) from exc

    return train_dataset, test_dataset, cfg.class_names
