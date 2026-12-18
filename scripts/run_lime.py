"""Executable script for the LIME Titanic survival explainability experiment."""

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

from config.config import LIMEConfig, LIME_FIGURES_DIR, RESULTS_DIR
from explainable_ai.data_loader import load_titanic_data
from explainable_ai.evaluation import evaluate_classification
from explainable_ai.lime_explainer import (
    create_lime_tabular_explainer,
    explain_instance_lime,
    extract_lime_weights,
    make_dataframe_predict_fn,
    select_class_examples,
)
from explainable_ai.model_training import train_gradient_boosting_classifier
from explainable_ai.preprocessing import prepare_titanic_data
from explainable_ai.utils import ensure_dir, save_json, set_seed, setup_logger
from explainable_ai.visualization import (
    plot_confusion_matrix,
    plot_lime_comparison,
    plot_lime_explanation,
)


def run_lime_experiment(
    seed: int = 42,
    n_estimators: int = 100,
    num_samples: int = 2000,
    titanic_csv: Path | None = None,
    figures_dir: Path = LIME_FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Execute the full LIME Titanic workflow and save figures and JSON results."""
    logger = setup_logger("run_lime")
    set_seed(seed)
    ensure_dir(figures_dir)
    ensure_dir(results_dir)

    cfg = LIMEConfig(random_state=seed, n_estimators=n_estimators, num_samples=num_samples)

    raw_df = load_titanic_data(local_path=titanic_csv)
    prep = prepare_titanic_data(
        raw_df,
        features=cfg.features,
        target=cfg.target,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
    )
    logger.info(
        "Prepared Titanic dataset: train=%d, test=%d, features=%s",
        len(prep.X_train),
        len(prep.X_test),
        prep.feature_names,
    )

    model = train_gradient_boosting_classifier(
        prep.X_train,
        prep.y_train,
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        random_state=cfg.random_state,
    )
    y_pred = model.predict(prep.X_test)
    y_proba = model.predict_proba(prep.X_test)
    metrics = evaluate_classification(prep.y_test, y_pred, class_names=cfg.class_names)
    logger.info(
        "Gradient Boosting accuracy: %.4f | F1: %.4f", metrics["accuracy"], metrics["f1"]
    )

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=cfg.class_names,
        title="Gradient Boosting Confusion Matrix (Titanic Test Set)",
        save_path=figures_dir / "lime_confusion_matrix.png",
    )

    predict_fn = make_dataframe_predict_fn(model, prep.feature_names)
    explainer = create_lime_tabular_explainer(
        X_train=prep.X_train,
        feature_names=prep.feature_names,
        class_names=cfg.class_names,
        categorical_features=prep.categorical_indices,
        categorical_names=prep.categorical_names,
        random_state=cfg.random_state,
    )

    selected = select_class_examples(prep.y_test, y_pred=y_pred, prefer_correct=True)
    idx_non_survivor = selected[0]
    idx_survivor = selected[1]

    exp_survivor = explain_instance_lime(
        explainer,
        prep.X_test.iloc[idx_survivor],
        predict_fn=predict_fn,
        num_features=cfg.num_features,
        num_samples=cfg.num_samples,
        labels=(0, 1),
    )
    exp_non_survivor = explain_instance_lime(
        explainer,
        prep.X_test.iloc[idx_non_survivor],
        predict_fn=predict_fn,
        num_features=cfg.num_features,
        num_samples=cfg.num_samples,
        labels=(0, 1),
    )

    weights_survivor = extract_lime_weights(exp_survivor, label=1)
    weights_non_survivor = extract_lime_weights(exp_non_survivor, label=1)

    plot_lime_explanation(
        exp_survivor,
        label=1,
        title=(
            f"LIME Explanation — Passenger #{idx_survivor} "
            f"(Actual: Survived, Predicted: {cfg.class_names[int(y_pred[idx_survivor])]})"
        ),
        save_path=figures_dir / "lime_passenger_survived.png",
    )
    plot_lime_explanation(
        exp_non_survivor,
        label=1,
        title=(
            f"LIME Explanation — Passenger #{idx_non_survivor} "
            f"(Actual: Did Not Survive, Predicted: {cfg.class_names[int(y_pred[idx_non_survivor])]})"
        ),
        save_path=figures_dir / "lime_passenger_not_survived.png",
    )
    plot_lime_comparison(
        weights_survivor,
        weights_non_survivor,
        label_a=f"Passenger #{idx_survivor} (Survived)",
        label_b=f"Passenger #{idx_non_survivor} (Did Not Survive)",
        title="LIME Local Feature Weights Comparison (Contribution Toward Survived)",
        save_path=figures_dir / "lime_comparison.png",
    )
    plt.close("all")

    def _passenger_record(idx: int, weights: list[tuple[str, float]], exp_obj) -> dict:
        return {
            "test_index": int(idx),
            "actual_label": cfg.class_names[int(prep.y_test.iloc[idx])],
            "predicted_label": cfg.class_names[int(y_pred[idx])],
            "survival_probability": float(y_proba[idx, 1]),
            "local_surrogate_r2": float(exp_obj.score),
            "features": {k: float(v) for k, v in prep.X_test.iloc[idx].to_dict().items()},
            "lime_weights_for_survived": [
                {"condition": cond, "weight": float(w)} for cond, w in weights
            ],
        }

    summary = {
        "dataset": {
            "name": "Titanic Passenger Survival",
            "raw_rows": int(len(raw_df)),
            "train_samples": int(len(prep.X_train)),
            "test_samples": int(len(prep.X_test)),
            "features": prep.feature_names,
            "categorical_mappings": prep.categorical_mappings,
            "survival_rate_train": float(prep.y_train.mean()),
            "survival_rate_test": float(prep.y_test.mean()),
        },
        "model": {
            "type": "GradientBoostingClassifier",
            "n_estimators": cfg.n_estimators,
            "learning_rate": cfg.learning_rate,
            "max_depth": cfg.max_depth,
            "random_state": cfg.random_state,
        },
        "metrics": metrics,
        "explained_passengers": {
            "survived_example": _passenger_record(idx_survivor, weights_survivor, exp_survivor),
            "not_survived_example": _passenger_record(
                idx_non_survivor, weights_non_survivor, exp_non_survivor
            ),
        },
    }

    save_json(summary, results_dir / "lime_results.json")
    logger.info("Saved LIME figures to %s and results to %s", figures_dir, results_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LIME Titanic XAI experiment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--titanic-csv", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=LIME_FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    run_lime_experiment(
        seed=args.seed,
        n_estimators=args.n_estimators,
        num_samples=args.num_samples,
        titanic_csv=args.titanic_csv,
        figures_dir=args.figures_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
