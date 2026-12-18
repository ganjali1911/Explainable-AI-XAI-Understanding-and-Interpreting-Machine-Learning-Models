"""Executable script for the SHAP Breast Cancer explainability experiment."""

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

from config.config import RESULTS_DIR, SHAPConfig, SHAP_FIGURES_DIR
from explainable_ai.data_loader import load_breast_cancer_data
from explainable_ai.evaluation import evaluate_classification
from explainable_ai.model_training import train_random_forest
from explainable_ai.preprocessing import split_tabular_data
from explainable_ai.shap_explainer import (
    build_local_explanation,
    compute_global_shap_importance,
    create_shap_tree_explainer,
    extract_class_shap_values,
    verify_local_accuracy,
)
from explainable_ai.utils import ensure_dir, save_json, set_seed, setup_logger
from explainable_ai.visualization import (
    plot_confusion_matrix,
    plot_shap_force,
    plot_shap_summary_bar,
    plot_shap_summary_dot,
    plot_shap_waterfall,
)


def run_shap_experiment(
    seed: int = 42,
    n_estimators: int = 100,
    sample_index: int = 0,
    explained_class_index: int = 1,
    figures_dir: Path = SHAP_FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Execute the full SHAP workflow and save figures and JSON results."""
    logger = setup_logger("run_shap")
    set_seed(seed)
    ensure_dir(figures_dir)
    ensure_dir(results_dir)

    cfg = SHAPConfig(
        random_state=seed,
        n_estimators=n_estimators,
        sample_index=sample_index,
        explained_class_index=explained_class_index,
    )

    bundle = load_breast_cancer_data()
    logger.info(
        "Loaded Breast Cancer dataset: %d samples, %d features, classes=%s",
        bundle.X.shape[0],
        bundle.X.shape[1],
        bundle.class_names,
    )

    X_train, X_test, y_train, y_test = split_tabular_data(
        bundle.X,
        bundle.y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=True,
    )

    model = train_random_forest(
        X_train,
        y_train,
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        random_state=cfg.random_state,
    )
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    metrics = evaluate_classification(y_test, y_pred, class_names=bundle.class_names)
    logger.info("Random Forest accuracy: %.4f | F1: %.4f", metrics["accuracy"], metrics["f1"])

    explainer = create_shap_tree_explainer(model)
    raw_shap_values = explainer.shap_values(X_test)
    sv_class, base_value = extract_class_shap_values(
        raw_shap_values,
        explainer.expected_value,
        class_index=cfg.explained_class_index,
    )

    explained_class_name = bundle.class_names[cfg.explained_class_index]
    importance_df = compute_global_shap_importance(sv_class, bundle.feature_names)

    # Global and confusion matrix visualizations
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=bundle.class_names,
        title="Random Forest Confusion Matrix (Breast Cancer Test Set)",
        save_path=figures_dir / "shap_confusion_matrix.png",
    )
    plot_shap_summary_dot(
        sv_class,
        X_test,
        title=f"SHAP Summary Dot Plot (Class {cfg.explained_class_index}: {explained_class_name})",
        max_display=cfg.max_display,
        save_path=figures_dir / "shap_summary_dot.png",
    )
    plot_shap_summary_bar(
        sv_class,
        X_test,
        title=f"SHAP Feature Importance (Mean |SHAP|, Class: {explained_class_name})",
        max_display=cfg.max_display,
        save_path=figures_dir / "shap_summary_bar.png",
    )

    # Local explanation for selected test patient
    idx = cfg.sample_index
    actual_label = bundle.class_names[int(y_test.iloc[idx])]
    predicted_label = bundle.class_names[int(y_pred[idx])]
    predicted_prob = float(y_proba[idx, cfg.explained_class_index])
    local_check = verify_local_accuracy(sv_class[idx], base_value, predicted_prob)

    local_exp = build_local_explanation(
        sv_row=sv_class[idx],
        base_value=base_value,
        feature_values=X_test.iloc[idx],
        feature_names=bundle.feature_names,
    )
    plot_shap_waterfall(
        local_exp,
        title=(
            f"SHAP Waterfall — Test Sample {idx} "
            f"(Actual: {actual_label}, Predicted: {predicted_label})"
        ),
        max_display=cfg.max_display,
        save_path=figures_dir / "shap_waterfall_sample.png",
    )
    plot_shap_force(
        base_value=base_value,
        sv_row=sv_class[idx],
        feature_row=X_test.iloc[idx],
        feature_names=bundle.feature_names,
        title=f"SHAP Force Plot — Test Sample {idx} (Class: {explained_class_name})",
        save_path=figures_dir / "shap_force_sample.png",
    )
    plt.close("all")

    top_contributors = sorted(
        zip(bundle.feature_names, sv_class[idx], X_test.iloc[idx]),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:8]

    summary = {
        "dataset": {
            "name": "Breast Cancer Wisconsin (Diagnostic)",
            "n_samples": int(bundle.df.shape[0]),
            "n_features": int(len(bundle.feature_names)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "class_names": list(bundle.class_names),
            "target_distribution": bundle.y.value_counts().sort_index().to_dict(),
        },
        "model": {
            "type": "RandomForestClassifier",
            "n_estimators": cfg.n_estimators,
            "random_state": cfg.random_state,
        },
        "metrics": metrics,
        "explained_class": {
            "index": cfg.explained_class_index,
            "name": explained_class_name,
            "base_value": base_value,
        },
        "top_global_features": importance_df.head(10).to_dict(orient="records"),
        "local_sample": {
            "test_index": idx,
            "actual_label": actual_label,
            "predicted_label": predicted_label,
            "predicted_probability_for_explained_class": predicted_prob,
            "local_accuracy_check": local_check,
            "top_contributions": [
                {"feature": f, "shap_value": float(v), "feature_value": float(val)}
                for f, v, val in top_contributors
            ],
        },
    }

    save_json(summary, results_dir / "shap_results.json")
    logger.info("Saved SHAP figures to %s and results to %s", figures_dir, results_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SHAP Breast Cancer XAI experiment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--class-index", type=int, default=1, choices=[0, 1])
    parser.add_argument("--figures-dir", type=Path, default=SHAP_FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    run_shap_experiment(
        seed=args.seed,
        n_estimators=args.n_estimators,
        sample_index=args.sample_index,
        explained_class_index=args.class_index,
        figures_dir=args.figures_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
