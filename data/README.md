# Data Directory

This directory stores locally cached datasets and intermediate processed files. Large raw downloads (such as CIFAR-10) are excluded from Git tracking via `.gitignore`.

## Datasets Used in This Project

| Experiment | Dataset | Source / Loader | Local Cache / Fallback |
|---|---|---|---|
| **SHAP** | Breast Cancer Wisconsin (Diagnostic) | `sklearn.datasets.load_breast_cancer()` (bundled offline with scikit-learn) | Bundled with scikit-learn |
| **LIME** | Titanic Passenger Survival | `seaborn.load_dataset("titanic")` (downloads from mwaskom/seaborn-data on first run) | `data/raw/titanic.csv` (optional local fallback) |
| **PDP & ICE** | California Housing | `sklearn.datasets.fetch_california_housing()` (downloads from StatLib/scikit-learn on first run) | `~/scikit_learn_data` or `data/raw/` |
| **Grad-CAM** | CIFAR-10 | `torchvision.datasets.CIFAR10(root=data/raw)` (downloads ~170 MB on first run) | `data/raw/cifar-10-batches-py/` |

## Subdirectories

- `raw/` — Raw downloaded datasets (e.g., CIFAR-10 archives or local CSV fallbacks).
- `processed/` — Optional cleaned tabular exports.
- `external/` — Any external reference files.

See [DATASET_DOCUMENTATION.md](../docs/DATASET_DOCUMENTATION.md) for detailed feature descriptions, preprocessing notes, limitations, and attributions.
