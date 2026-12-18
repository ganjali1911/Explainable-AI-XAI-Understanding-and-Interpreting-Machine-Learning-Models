"""Core reusable package for the Explainable AI (XAI) portfolio project."""

from explainable_ai.data_loader import (
    DatasetBundle,
    load_breast_cancer_data,
    load_california_housing_data,
    load_cifar10_data,
    load_titanic_data,
    validate_dataframe,
)
from explainable_ai.evaluation import (
    build_xai_comparison_table,
    evaluate_classification,
    evaluate_regression,
    format_metrics_summary,
)
from explainable_ai.gradcam import GradCAM, find_correct_and_incorrect_examples
from explainable_ai.lime_explainer import (
    create_lime_tabular_explainer,
    explain_instance_lime,
    extract_lime_weights,
    make_dataframe_predict_fn,
    select_class_examples,
)
from explainable_ai.model_training import (
    CIFAR10CNN,
    evaluate_cifar10_model,
    load_torch_checkpoint,
    save_torch_checkpoint,
    train_cifar10_cnn,
    train_gradient_boosting_classifier,
    train_gradient_boosting_regressor,
    train_random_forest,
)
from explainable_ai.pdp_explainer import (
    compute_1d_pdp,
    compute_2d_pdp,
    compute_ice,
    validate_feature_names,
)
from explainable_ai.preprocessing import (
    TitanicPreprocessedData,
    denormalize_image_tensor,
    get_cifar10_transforms,
    prepare_titanic_data,
    split_tabular_data,
)
from explainable_ai.shap_explainer import (
    build_local_explanation,
    compute_global_shap_importance,
    create_shap_tree_explainer,
    extract_class_shap_values,
    verify_local_accuracy,
)
from explainable_ai.utils import (
    ensure_dir,
    get_device,
    save_figure,
    save_json,
    set_seed,
    setup_logger,
)

__all__ = [
    "CIFAR10CNN",
    "DatasetBundle",
    "GradCAM",
    "TitanicPreprocessedData",
    "build_local_explanation",
    "build_xai_comparison_table",
    "compute_1d_pdp",
    "compute_2d_pdp",
    "compute_global_shap_importance",
    "compute_ice",
    "create_lime_tabular_explainer",
    "create_shap_tree_explainer",
    "denormalize_image_tensor",
    "ensure_dir",
    "evaluate_cifar10_model",
    "evaluate_classification",
    "evaluate_regression",
    "explain_instance_lime",
    "extract_class_shap_values",
    "extract_lime_weights",
    "find_correct_and_incorrect_examples",
    "format_metrics_summary",
    "get_cifar10_transforms",
    "get_device",
    "load_breast_cancer_data",
    "load_california_housing_data",
    "load_cifar10_data",
    "load_titanic_data",
    "load_torch_checkpoint",
    "make_dataframe_predict_fn",
    "prepare_titanic_data",
    "save_figure",
    "save_json",
    "save_torch_checkpoint",
    "select_class_examples",
    "set_seed",
    "setup_logger",
    "split_tabular_data",
    "train_cifar10_cnn",
    "train_gradient_boosting_classifier",
    "train_gradient_boosting_regressor",
    "train_random_forest",
    "validate_dataframe",
    "validate_feature_names",
    "verify_local_accuracy",
]
