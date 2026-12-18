# Explainable AI (XAI): Understanding and Interpreting Machine Learning Models

A complete, reproducible, beginner-friendly **Explainable AI (XAI)** portfolio project that demonstrates how complex machine learning and deep learning models make predictions—implemented as a modular Python package, six educational Jupyter notebooks, executable CLI scripts, automated unit tests, and comprehensive theoretical documentation.

---

## Table of Contents
1. [What Is Explainable AI & Why This Project Matters](#what-is-explainable-ai--why-this-project-matters)
2. [Project Objectives & Four Techniques Covered](#project-objectives--four-techniques-covered)
3. [Datasets & Models Overview](#datasets--models-overview)
4. [Project Architecture & Repository Structure](#project-architecture--repository-structure)
5. [Implemented XAI Workflows & Key Findings](#implemented-xai-workflows--key-findings)
6. [Visualization Gallery](#visualization-gallery)
7. [Model Evaluation Summary](#model-evaluation-summary)
8. [Installation & Usage](#installation--usage)
9. [Running Notebooks, Scripts & Tests](#running-notebooks-scripts--tests)
10. [Documentation Index](#documentation-index)
11. [Limitations, Ethics & References](#limitations-ethics--references)
12. [Dataset Attribution & License](#dataset-attribution--license)

---

## What Is Explainable AI & Why This Project Matters

Modern machine learning models—such as Random Forests, Gradient Boosted Trees, and Convolutional Neural Networks (CNNs)—deliver high predictive performance by combining thousands or millions of internal computations. Without transparency, they behave as **black boxes**.

**Explainable AI (XAI)** helps humans answer *why* a model produced a specific prediction or behaves a certain way overall—supporting **trust**, **fairness auditing**, **model debugging**, and **regulatory compliance** (such as GDPR and the EU AI Act).

---

## Project Objectives & Four Techniques Covered

This repository demonstrates both **global** and **local** explainability across tabular and image tasks using four primary toolkits (plus ICE curves and theoretical coverage of Feature Importance and Counterfactual Explanations):

| Technique | Scope | Model Access | Data Domain | Notebook |
|---|---|---|---|---|
| **SHAP** (Shapley Additive Explanations) | Global & Local | Fast TreeSHAP (and model-agnostic theory) | Tabular Classification | [02_SHAP_Model_Explainability.ipynb](notebooks/02_SHAP_Model_Explainability.ipynb) |
| **LIME** (Local Interpretable Model-Agnostic Explanations) | Local | Model-agnostic | Tabular Classification | [03_LIME_Model_Explainability.ipynb](notebooks/03_LIME_Model_Explainability.ipynb) |
| **PDP & ICE** (Partial Dependence & Individual Conditional Expectation) | Global & Subgroup Curves | Model-agnostic | Tabular Regression | [04_PDP_and_ICE_Analysis.ipynb](notebooks/04_PDP_and_ICE_Analysis.ipynb) |
| **Grad-CAM** (Gradient-weighted Class Activation Mapping) | Local Spatial | Model-specific (CNNs) | Image Classification | [05_GradCAM_Image_Explainability.ipynb](notebooks/05_GradCAM_Image_Explainability.ipynb) |

---

## Datasets & Models Overview

| Experiment | Dataset | Size | Model Used | Target |
|---|---|---|---|---|
| **SHAP** | Breast Cancer Wisconsin (Diagnostic) | 569 rows, 30 features | `RandomForestClassifier` (`n_estimators=100`) | `malignant` (0) vs `benign` (1) |
| **LIME** | Titanic Passenger Survival | 891 rows, 7 features | `GradientBoostingClassifier` (`n_estimators=100`) | `Did Not Survive` (0) vs `Survived` (1) |
| **PDP & ICE** | California Housing | 20,640 rows, 8 features | `GradientBoostingRegressor` (`n_estimators=100`) | `MedHouseVal` (`$100,000`s) |
| **Grad-CAM** | CIFAR-10 | 60,000 `32×32` RGB images | `CIFAR10CNN` (3-block CNN, `620,810` params) | 10 object classes |

---

## Project Architecture & Repository Structure

Reusable code lives in `src/explainable_ai/`, central settings in `config/config.py`, CLI pipelines in `scripts/`, educational walkthroughs in `notebooks/`, generated plots/JSON summaries in `reports/`, and offline-safe unit tests in `tests/`.

```
Explainable-AI-Model-Explainability/
├── config/config.py                  # Paths, seeds, and experiment configs
├── data/                             # Dataset README & local raw/processed cache dirs
├── docs/                             # Theory, methodology, datasets, models, ethics, comparison, troubleshooting
├── models/                           # Saved PyTorch checkpoint directory (cifar10_cnn.pt)
├── notebooks/
│   ├── 01_Introduction_to_Explainable_AI.ipynb
│   ├── 02_SHAP_Model_Explainability.ipynb
│   ├── 03_LIME_Model_Explainability.ipynb
│   ├── 04_PDP_and_ICE_Analysis.ipynb
│   ├── 05_GradCAM_Image_Explainability.ipynb
│   └── 06_XAI_Methods_Comparison.ipynb
├── reports/
│   ├── figures/{shap,lime,pdp,gradcam}/
│   ├── results/*.json
│   └── analysis_report.md
├── scripts/                          # run_shap.py, run_lime.py, run_pdp.py, run_gradcam.py, run_all.py
├── src/explainable_ai/               # Reusable Python package
└── tests/                            # Offline pytest unit test suite
```

### Key Technical Corrections Made Over Original Exploratory Drafts
- **SHAP:** Fixed contradictory malignant/benign sign descriptions, corrected 3D SHAP array slicing in local plots, added stratified splitting, and verified exact local accuracy (`base_value + sum(SHAP) == predicted_proba`).
- **LIME:** Unified 6- vs 7-feature preprocessing into one leak-free training-only imputation/encoding pipeline, registered categorical features properly (`pclass`, `sex`, `embarked`), eliminated sklearn feature-name warnings, selected test passengers programmatically, and fixed swapped comparison legend labels.
- **PDP & ICE:** Fixed the `HouseAge` 1D vs 2D mismatch, switched to named feature columns, used `method="brute"` so PDP plots match true `$100,000` target units alongside ICE curves, and added MAE and $R^2$ metrics.
- **Grad-CAM:** Resolved the incompatible ImageNet ResNet18 (1,000 classes) vs CIFAR-10 (10 classes) mismatch by building and training `CIFAR10CNN` natively on CIFAR-10, replaced deprecated `register_backward_hook` with a forward + tensor gradient hook, replaced loop/Kronecker resizing with `F.interpolate`, and added hook cleanup and zero-map safety.

---

## Implemented XAI Workflows & Key Findings

- **SHAP (`reports/results/shap_results.json`):** Top global predictors of tumor malignancy/benignity are `worst area` (`0.0669`), `worst concave points` (`0.0630`), `worst radius` (`0.0487`), and `worst perimeter` (`0.0454`). For Test Patient `#0` (`malignant`), baseline `P(benign) = 0.6245` is pushed down by `-0.6245` to `0.0000` (`abs_error = 2.22e-16`).
- **LIME (`reports/results/lime_results.json`):** Contrasting two 3rd-class passengers shows how `sex=female` (`+0.3417`) lifted Passenger `#4` to `62.49%` survival probability while `sex=male` (`-0.3476`) and `embarked=S` (`-0.0511`) drove Passenger `#0` down to `9.38%`.
- **PDP & ICE (`reports/results/pdp_results.json`):** `MedInc` raises average predicted house value from `1.2895` (`$128,953`) to `3.6002` (`$360,022`), while `HouseAge` has a modest effect (`1.9698` to `2.2406`). ICE curves show parallel upward slopes with wide vertical baseline shifts driven by location and other district attributes.
- **Grad-CAM (`reports/results/gradcam_results.json`):** `CIFAR10CNN` reaches `72.72%` test accuracy after 5 epochs. Grad-CAM highlights object regions on correct predictions (`cat` `#0` at `64.93%`, `ship` `#1` at `98.08%`) and helps diagnose visual confusion on misclassified samples (`airplane` `#3` predicted as `ship` at `51.30%`).

---

## Visualization Gallery

| SHAP Summary Dot Plot | LIME Local Comparison |
|---|---|
| ![SHAP Summary Dot Plot](reports/figures/shap/shap_summary_dot.png) | ![LIME Comparison](reports/figures/lime/lime_comparison.png) |

| ICE + PDP (`MedInc`) | Grad-CAM Correct vs Incorrect |
|---|---|
| ![ICE and PDP for MedInc](reports/figures/pdp/ice_medinc.png) | ![Grad-CAM Correct vs Incorrect](reports/figures/gradcam/gradcam_correct_vs_incorrect.png) |

All 20 generated figures are organized under `reports/figures/`.

---

## Model Evaluation Summary

| Experiment | Model | Dataset | Key Test Metrics (`random_state=42`) |
|---|---|---|---|
| SHAP | `RandomForestClassifier` | Breast Cancer (114 test) | Accuracy `95.61%`, Precision `0.9589`, Recall `0.9722`, F1 `0.9655` |
| LIME | `GradientBoostingClassifier` | Titanic (179 test) | Accuracy `79.89%`, Precision `0.7895`, Recall `0.6522`, F1 `0.7143` |
| PDP & ICE | `GradientBoostingRegressor` | California Housing (4,128 test) | MAE `0.3716`, RMSE `0.5422`, $R^2$ `0.7756` |
| Grad-CAM | `CIFAR10CNN` (5 epochs) | CIFAR-10 (10,000 test) | Accuracy `72.72%`, Weighted Precision `0.7286`, Weighted F1 `0.7236` |

---

## Installation & Usage

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

# 2. Install dependencies and package
pip install -r requirements.txt
pip install -e .
```

See [USAGE.md](USAGE.md) for step-by-step beginner instructions.

---

## Running Notebooks, Scripts & Tests

- **Launch JupyterLab** and execute `notebooks/01` through `06` in sequence:
  ```bash
  jupyter lab
  ```
- **Run individual CLI experiments:**
  ```bash
  python scripts/run_shap.py
  python scripts/run_lime.py
  python scripts/run_pdp.py
  python scripts/run_gradcam.py --epochs 5
  ```
- **Run all experiments together** (pass `--reuse-gradcam-checkpoint` if `models/cifar10_cnn.pt` already exists):
  ```bash
  python scripts/run_all.py
  ```
- **Run automated offline unit tests:**
  ```bash
  pytest
  ```

---

## Documentation Index

- [USAGE.md](USAGE.md) — Beginner installation and execution guide
- [CONTRIBUTING.md](CONTRIBUTING.md) — Development and pull-request standards
- [CHANGELOG.md](CHANGELOG.md) — Version history and technical fixes
- [reports/analysis_report.md](reports/analysis_report.md) — Full experimental findings report
- [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) — Scope and architecture
- [docs/THEORY_AND_CONCEPTS.md](docs/THEORY_AND_CONCEPTS.md) — Complete XAI theory, math, applications, and glossary
- [docs/XAI_METHODOLOGY.md](docs/XAI_METHODOLOGY.md) — Method-by-method engineering workflow
- [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md) — Features, preprocessing, limitations, and sources
- [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md) — Model architectures and hyperparameters
- [docs/TECHNICAL_IMPLEMENTATION.md](docs/TECHNICAL_IMPLEMENTATION.md) — Package module interactions
- [docs/ETHICS_AND_LIMITATIONS.md](docs/ETHICS_AND_LIMITATIONS.md) — Bias, fairwashing, privacy, and high-stakes caveats
- [docs/METHODS_COMPARISON.md](docs/METHODS_COMPARISON.md) — Ten-criteria comparison table
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Common errors and fixes

---

## Limitations, Ethics & References

- Post-hoc explanations approximate or summarize model behavior; passing an XAI check is **not proof of fairness**.
- Correlated features affect SHAP credit splitting and can cause PDPs to extrapolate into unrealistic combinations.
- Grad-CAM spatial resolution on `32×32` CIFAR-10 images is coarse and shows logit sensitivity rather than causal proof.

**Key References:**
1. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS.
2. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME)*. KDD.
3. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine (PDP)*. Annals of Statistics.
4. Goldstein, A., et al. (2015). *Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation (ICE)*. JCGS.
5. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.

---

## Dataset Attribution & License

- **Project Code & Documentation License:** [MIT License](LICENSE)
- **Third-Party Datasets:** Breast Cancer Wisconsin (UCI / scikit-learn), Titanic (historical passenger manifest via seaborn-data), California Housing (Pace & Barry 1997 / StatLib via scikit-learn), and CIFAR-10 (Krizhevsky 2009 via torchvision) remain subject to their respective original terms and attributions documented in [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md).
