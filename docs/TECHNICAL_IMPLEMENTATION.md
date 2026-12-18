# Technical Implementation

## Package Architecture (`src/explainable_ai/`)

The repository separates reusable engineering logic from educational notebooks and CLI scripts:

```
config/config.py                  -> Paths, seeds, and experiment dataclasses
src/explainable_ai/
  ├── utils.py                    -> Seeds, device selection, logging, JSON/figure saving
  ├── data_loader.py              -> Breast Cancer, Titanic, California Housing, CIFAR-10 loaders + validation
  ├── preprocessing.py            -> Stratified splits, leak-free Titanic pipeline, CIFAR-10 transforms
  ├── model_training.py           -> RandomForest, GradientBoosting, CIFAR10CNN & training/checkpointing
  ├── shap_explainer.py           -> TreeExplainer, version-safe class slicing, local accuracy verification
  ├── lime_explainer.py           -> DataFrame-wrapped predict_fn, LimeTabularExplainer, class example finder
  ├── pdp_explainer.py            -> Named-feature 1D/2D PDP and ICE computation
  ├── gradcam.py                  -> Reusable GradCAM class (forward + tensor gradient hooks, bilinear resize)
  ├── evaluation.py               -> Classification/regression metrics & XAI comparison table
  └── visualization.py            -> Consistent Matplotlib/Seaborn plotters saving to reports/figures/
scripts/                          -> CLI wrappers (run_shap.py, run_lime.py, run_pdp.py, run_gradcam.py, run_all.py)
notebooks/                        -> Educational walkthroughs calling explainable_ai modules
tests/                            -> Offline-safe pytest unit tests
```

## Key Engineering Safeguards
1. **Zero Train/Test Leakage:** Titanic imputation and encoding are fitted strictly on `X_train` after stratified splitting.
2. **SHAP Output Normalization:** `extract_class_shap_values()` supports both 2-element list outputs and 3D `(N, F, C)` arrays.
3. **LIME Feature-Name Consistency:** `make_dataframe_predict_fn()` preserves column names when LIME feeds NumPy arrays to scikit-learn.
4. **Grad-CAM Hook Safety:** Uses `register_forward_hook` + `output.register_hook`, enables `torch.enable_grad()` internally, handles zero-valued maps without NaN, and detaches hooks cleanly via `with GradCAM(...)`.
