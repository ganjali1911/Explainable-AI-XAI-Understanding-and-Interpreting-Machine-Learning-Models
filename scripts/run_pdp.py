"""Executable script for the PDP and ICE California Housing explainability experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.config import PDPConfig, PDP_FIGURES_DIR, RESULTS_DIR
from explainable_ai.data_loader import load_california_housing_data
from explainable_ai.evaluation import evaluate_regression
from explainable_ai.model_training import train_gradient_boosting_regressor
from explainable_ai.pdp_explainer import compute_1d_pdp, compute_2d_pdp, compute_ice
from explainable_ai.preprocessing import split_tabular_data
from explainable_ai.utils import ensure_dir, save_json, set_seed, setup_logger
from explainable_ai.visualization import (
    plot_ice_with_pdp,
    plot_pdp_2d,
    plot_pdp_multiple,
    plot_pdp_single,
)


def run_pdp_experiment(
    seed: int = 42,
    n_estimators: int = 100,
    figures_dir: Path = PDP_FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Execute the full PDP and ICE California Housing workflow."""
    logger = setup_logger("run_pdp")
    set_seed(seed)
    ensure_dir(figures_dir)
    ensure_dir(results_dir)

    cfg = PDPConfig(random_state=seed, n_estimators=n_estimators)
    bundle = load_california_housing_data()
    logger.info(
        "Loaded California Housing dataset: %d samples, features=%s",
        bundle.X.shape[0],
        bundle.feature_names,
    )

    X_train, X_test, y_train, y_test = split_tabular_data(
        bundle.X,
        bundle.y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=False,
    )

    model = train_gradient_boosting_regressor(
        X_train,
        y_train,
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        random_state=cfg.random_state,
    )
    y_pred = model.predict(X_test)
    metrics = evaluate_regression(y_test, y_pred)
    logger.info(
        "Gradient Boosting Regressor | MAE: %.4f | RMSE: %.4f | R2: %.4f",
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
    )

    pdp_medinc = compute_1d_pdp(model, X_train, "MedInc", grid_resolution=cfg.grid_resolution)
    pdp_houseage = compute_1d_pdp(model, X_train, "HouseAge", grid_resolution=cfg.grid_resolution)
    pdp_2d = compute_2d_pdp(
        model, X_train, cfg.interaction_pair, grid_resolution=cfg.grid_resolution_2d
    )
    ice_medinc = compute_ice(
        model,
        X_train,
        "MedInc",
        grid_resolution=cfg.grid_resolution,
        max_samples=cfg.ice_samples,
        random_state=cfg.random_state,
    )

    plot_pdp_single(
        pdp_medinc,
        xlabel="Median Income (MedInc, in $10,000s)",
        title="1D Partial Dependence Plot: Median Income (MedInc)",
        save_path=figures_dir / "pdp_medinc.png",
    )
    plot_pdp_single(
        pdp_houseage,
        xlabel="Median House Age (HouseAge, years)",
        title="1D Partial Dependence Plot: House Age (HouseAge)",
        save_path=figures_dir / "pdp_houseage.png",
    )
    plot_pdp_multiple(
        model,
        X_train,
        features=cfg.multi_features,
        grid_resolution=cfg.grid_resolution,
        save_path=figures_dir / "pdp_multiple_features.png",
    )
    plot_pdp_2d(
        model,
        X_train,
        feature_pair=cfg.interaction_pair,
        grid_resolution=cfg.grid_resolution_2d,
        save_path=figures_dir / "pdp_2d_medinc_houseage.png",
    )
    plot_ice_with_pdp(
        ice_medinc,
        max_lines=cfg.ice_subsample,
        save_path=figures_dir / "ice_medinc.png",
    )
    plt.close("all")

    summary = {
        "dataset": {
            "name": "California Housing",
            "n_samples": int(bundle.df.shape[0]),
            "n_features": int(len(bundle.feature_names)),
            "features": bundle.feature_names,
            "target": bundle.target_name,
            "target_unit": "$100,000s",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_target_mean": float(y_test.mean()),
        },
        "model": {
            "type": "GradientBoostingRegressor",
            "n_estimators": cfg.n_estimators,
            "learning_rate": cfg.learning_rate,
            "max_depth": cfg.max_depth,
            "random_state": cfg.random_state,
        },
        "metrics": metrics,
        "pdp_summary": {
            "medinc_grid_min": float(pdp_medinc["grid_values"].min()),
            "medinc_grid_max": float(pdp_medinc["grid_values"].max()),
            "medinc_pred_min": float(pdp_medinc["average"].min()),
            "medinc_pred_max": float(pdp_medinc["average"].max()),
            "houseage_grid_min": float(pdp_houseage["grid_values"].min()),
            "houseage_grid_max": float(pdp_houseage["grid_values"].max()),
            "houseage_pred_min": float(pdp_houseage["average"].min()),
            "houseage_pred_max": float(pdp_houseage["average"].max()),
            "pdp_2d_min": float(pdp_2d["average"].min()),
            "pdp_2d_max": float(pdp_2d["average"].max()),
            "ice_curves_computed": int(ice_medinc["individual"].shape[0]),
        },
    }

    save_json(summary, results_dir / "pdp_results.json")
    logger.info("Saved PDP/ICE figures to %s and results to %s", figures_dir, results_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PDP & ICE California Housing experiment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--figures-dir", type=Path, default=PDP_FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    run_pdp_experiment(
        seed=args.seed,
        n_estimators=args.n_estimators,
        figures_dir=args.figures_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
