"""Unit tests for PDP and ICE utilities using synthetic regression data."""

import pandas as pd
import pytest
from sklearn.datasets import make_regression

from explainable_ai.model_training import train_gradient_boosting_regressor
from explainable_ai.pdp_explainer import (
    compute_1d_pdp,
    compute_2d_pdp,
    compute_ice,
    validate_feature_names,
)


def test_validate_feature_names_errors_on_unknown():
    df = pd.DataFrame({"MedInc": [1.0, 2.0], "HouseAge": [10.0, 20.0]})
    assert validate_feature_names(df, ["MedInc"]) == ["MedInc"]
    with pytest.raises(ValueError, match="not found"):
        validate_feature_names(df, ["NonExistent"])


def test_pdp_1d_2d_and_ice_synthetic():
    X_arr, y_arr = make_regression(n_samples=120, n_features=4, noise=0.5, random_state=42)
    cols = ["MedInc", "HouseAge", "AveRooms", "AveOccup"]
    X = pd.DataFrame(X_arr, columns=cols)
    y = pd.Series(y_arr)

    model = train_gradient_boosting_regressor(X, y, n_estimators=20, random_state=42)

    pdp1 = compute_1d_pdp(model, X, "MedInc", grid_resolution=15)
    assert pdp1["grid_values"].shape == pdp1["average"].shape

    pdp2 = compute_2d_pdp(model, X, ("MedInc", "HouseAge"), grid_resolution=10)
    assert pdp2["average"].shape == (len(pdp2["grid_x"]), len(pdp2["grid_y"]))

    ice = compute_ice(model, X, "MedInc", grid_resolution=15, max_samples=30, random_state=42)
    assert ice["individual"].shape[0] == 30
    assert ice["individual"].shape[1] == len(ice["grid_values"])
