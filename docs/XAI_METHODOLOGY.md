# XAI Methodology

This document summarizes the practical engineering methodology implemented for each of the four XAI pipelines in `src/explainable_ai/`.

## 1. SHAP Methodology (`shap_explainer.py`)
- **Model:** `RandomForestClassifier` trained on stratified 80/20 split of Breast Cancer Wisconsin.
- **Explainer:** `shap.TreeExplainer(model)`.
- **Class Selection & Format Normalization:** `extract_class_shap_values()` handles both legacy list outputs and modern 3D `(n_samples, n_features, n_classes)` arrays, explicitly selecting Class `1` (`benign`) and documenting that positive SHAP values increase `P(benign)` while negative values push toward `malignant`.
- **Verification:** `verify_local_accuracy()` checks `base_value + sum(shap_values) == model.predict_proba(x)[1]` within numerical tolerance (`1e-4`).
- **Outputs:** Global beeswarm dot plot, mean `|SHAP|` bar chart, single-patient waterfall plot, and force plot.

## 2. LIME Methodology (`lime_explainer.py`)
- **Model:** `GradientBoostingClassifier` trained on leak-free preprocessed Titanic data (`pclass, sex, age, sibsp, parch, fare, embarked`).
- **Preprocessing Discipline:** Stratified train/test split happens *before* fitting median/mode `SimpleImputer` and `OrdinalEncoder` so test statistics never leak into training.
- **Explainer Configuration:** `LimeTabularExplainer` receives training statistics, explicit `categorical_features`, human-readable `categorical_names`, and a DataFrame-preserving `predict_proba` wrapper.
- **Sample Selection:** `select_class_examples()` locates one surviving and one non-surviving test passenger programmatically while logging both actual outcomes and model predictions.

## 3. PDP & ICE Methodology (`pdp_explainer.py`)
- **Model:** `GradientBoostingRegressor` on California Housing (`MedHouseVal` in `$100,000` units).
- **Feature Integrity:** `validate_feature_names()` enforces named column access rather than brittle integer indices.
- **Analyses:** 1D PDP for `MedInc` and `HouseAge`, 4-feature PDP grid, 2D interaction PDP for `(MedInc, HouseAge)`, and ICE curves overlaid with the average PDP curve on `MedInc`.

## 4. Grad-CAM Methodology (`gradcam.py`)
- **Model:** `CIFAR10CNN` (3-block CNN with `BatchNorm2d`, non-inplace `ReLU`, `MaxPool2d`, and a 10-class linear classifier head) trained natively on `32×32` CIFAR-10 images.
- **Hook Architecture:** Registers a forward hook on `model.conv3` that saves activations and attaches a tensor gradient hook (`output.register_hook`) to capture backward gradients without using deprecated `register_backward_hook`.
- **Heat-Map Computation:** Channel-wise global average pooling of gradients -> weighted sum of activations -> `ReLU` -> bilinear `F.interpolate` to `(32, 32)` -> safe `[0, 1]` normalization.
- **Evaluation:** Evaluates accuracy, confusion matrix, sample overlays, and programmatic `correct` vs `incorrect` comparisons.
