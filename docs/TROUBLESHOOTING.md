# Troubleshooting Guide

## 1. `ModuleNotFoundError: No module named 'explainable_ai'` or `'config'`
- **Cause:** Running a script or notebook without `src/` and project root on `sys.path`, or without installing the package in editable mode.
- **Fix:** From `Explainable-AI-Model-Explainability/`, run:
  ```bash
  pip install -e .
  ```
  All scripts in `scripts/` and notebooks in `notebooks/` also add the project root and `src/` to `sys.path` automatically.

## 2. Dataset Download Errors (Titanic, California Housing, CIFAR-10)
- **Cause:** Offline environment or blocked HTTPS download on first run.
- **Fix:**
  - **Titanic:** Place a local CSV at `data/raw/titanic.csv` (the loader checks this path before calling seaborn).
  - **California Housing:** Ensure internet access on the first run so `fetch_california_housing()` caches data under `~/scikit_learn_data`.
  - **CIFAR-10:** Requires ~170 MB download on first run to `data/raw/`. Alternatively download `cifar-10-python.tar.gz` manually and place it in `data/raw/`.

## 3. SHAP Version / Dimension Errors (`IndexError` or wrong array shape)
- **Cause:** SHAP `<0.45` returned a list `[arr_class0, arr_class1]` for binary classifiers, whereas newer SHAP returns a 3D `ndarray` `(n_samples, n_features, 2)`.
- **Fix:** Use `explainable_ai.shap_explainer.extract_class_shap_values()`, which normalizes both formats cleanly.

## 4. Scikit-learn `UserWarning: X does not have valid feature names` in LIME
- **Cause:** Fitting a scikit-learn model on a `pandas.DataFrame` and passing NumPy perturbation arrays directly from LIME.
- **Fix:** Use `make_dataframe_predict_fn(model, feature_names)` from `explainable_ai.lime_explainer`.

## 5. PyTorch / CUDA Out-of-Memory or Slow CPU Execution
- **Cause:** Training `CIFAR10CNN` for many epochs on CPU.
- **Fix:** Use quick settings:
  ```bash
  python scripts/run_gradcam.py --device cpu --epochs 3 --max-train-samples 10000
  ```
  Once trained, pass `--reuse-checkpoint` to load `models/cifar10_cnn.pt` directly without retraining.

## 6. Jupyter Kernel Cannot Find Virtual Environment Packages
- **Fix:** Register the `.venv` kernel explicitly:
  ```bash
  python -m ipykernel install --user --name explainable-ai --display-name "Python (explainable-ai)"
  ```
  Then select **Python (explainable-ai)** in JupyterLab or VS Code.
