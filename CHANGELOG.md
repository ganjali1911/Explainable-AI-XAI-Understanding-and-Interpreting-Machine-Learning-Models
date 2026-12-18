# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-12-18

### Added
- Created complete modular Python package `src/explainable_ai/` (`data_loader`, `preprocessing`, `model_training`, `shap_explainer`, `lime_explainer`, `pdp_explainer`, `gradcam`, `evaluation`, `visualization`, `utils`).
- Added centralized configuration in `config/config.py`.
- Added five CLI entry-point scripts (`run_shap.py`, `run_lime.py`, `run_pdp.py`, `run_gradcam.py`, `run_all.py`).
- Created six structured educational Jupyter notebooks (`01` through `06`) covering XAI foundations, SHAP, LIME, PDP/ICE, Grad-CAM, and cross-method synthesis.
- Added comprehensive documentation (`README.md`, `USAGE.md`, `CONTRIBUTING.md`, `LICENSE`, `docs/*.md`, `reports/analysis_report.md`).
- Added offline-safe `pytest` test suite in `tests/`.

### Fixed (Relative to Original Exploratory Notebooks)
- **SHAP:** Corrected contradictory class direction descriptions, fixed 3D SHAP array slicing bug in the local waterfall plot, added stratified splitting, full classification metrics, and numerical local-accuracy verification.
- **LIME:** Consolidated inconsistent 6- vs 7-feature preprocessing into a leak-free 7-feature pipeline fitted only on training data, registered categorical features properly, eliminated sklearn feature-name warnings, selected test passengers programmatically, and fixed swapped comparison legend labels.
- **PDP & ICE:** Fixed mismatched `HouseAge` 1D vs 2D cell, switched from fragile positional indices to named columns, added MAE and R² alongside RMSE, and added explicit units (`$100,000`s / `$10,000`s).
- **Grad-CAM:** Resolved the incompatible ImageNet ResNet18 (1,000 classes) vs CIFAR-10 (10 classes) pipeline by implementing and training `CIFAR10CNN` natively on CIFAR-10, replaced deprecated `register_backward_hook` with a forward + tensor gradient hook, replaced manual loop/kron resizing with `F.interpolate`, and added safe zero-map handling and hook cleanup.
