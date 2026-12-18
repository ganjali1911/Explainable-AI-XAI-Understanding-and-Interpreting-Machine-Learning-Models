# Dataset Documentation

## 1. Breast Cancer Wisconsin (Diagnostic) — SHAP Experiment
- **Source:** UCI Machine Learning Repository, bundled directly with `scikit-learn` (`sklearn.datasets.load_breast_cancer`).
- **Size:** 569 samples, 30 numeric features, 0 missing values.
- **Target:** Binary classification (`0 = malignant`, `1 = benign`).
- **Features:** Mean, standard error, and "worst" (largest) values for 10 cell-nucleus properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension).
- **Preprocessing:** Stratified 80/20 train/test split (`random_state=42`). Tree models require no feature scaling.
- **Limitations:** Small sample size (569 rows); strong multicollinearity across geometric measurements (radius, perimeter, area).
- **Attribution:** Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository.

## 2. Titanic Passenger Survival — LIME Experiment
- **Source:** Loaded via `seaborn.load_dataset("titanic")` (from `mwaskom/seaborn-data`) and cached locally at `data/raw/titanic.csv` after first download.
- **Size:** 891 passenger records in the standard training table.
- **Target:** Binary classification (`survived`: `0 = Did Not Survive`, `1 = Survived`).
- **Selected Features (7):** `pclass` (ticket class 1/2/3), `sex`, `age`, `sibsp` (siblings/spouses aboard), `parch` (parents/children aboard), `fare`, `embarked` (port C/Q/S).
- **Preprocessing:** Stratified 80/20 split first; training-only median imputation (`age`, `fare`), mode imputation (`embarked`, `pclass`), and ordinal encoding for categorical columns (`pclass`, `sex`, `embarked`).
- **Limitations:** Missing ages (~20% of records); historical survivorship bias reflects 1912 evacuation norms and should never be generalized to modern contexts.
- **Attribution:** Historical Titanic passenger manifest compiled in public ML benchmark datasets (originally distributed via Kaggle / OpenML / seaborn-data).

## 3. California Housing — PDP & ICE Experiment
- **Source:** StatLib repository via `scikit-learn` (`sklearn.datasets.fetch_california_housing`).
- **Size:** 20,640 block-group observations, 8 numeric features, 0 missing values.
- **Target:** Regression (`MedHouseVal`: median house value in **$100,000** units).
- **Features:** `MedInc` ($10,000s), `HouseAge` (years), `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`.
- **Preprocessing:** 80/20 train/test split (`random_state=42`).
- **Limitations:** Target values are capped at `5.00001` ($500,001) in the 1990 U.S. Census data, creating artificial plateaus at the upper end; strong spatial correlation between `Latitude` and `Longitude`.
- **Attribution:** Pace, R. Kelley and Ronald Barry (1997). *Sparse Spatial Autoregressions*, Statistics and Probability Letters, 33(3), 291–297 (derived from the 1990 U.S. Census).

## 4. CIFAR-10 — Grad-CAM Experiment
- **Source:** Canadian Institute For Advanced Research, loaded via `torchvision.datasets.CIFAR10` (downloads ~170 MB to `data/raw/` on first run).
- **Size:** 60,000 RGB images (`32×32` pixels): 50,000 training and 10,000 test images across 10 balanced classes.
- **Classes:** `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.
- **Preprocessing:** Training augmentation (`RandomCrop(32, padding=4)`, `RandomHorizontalFlip()`) + `ToTensor()` + CIFAR-10 channel normalization (`mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`).
- **Limitations:** Very low `32×32` spatial resolution limits fine-grained localization compared to high-resolution datasets.
- **Attribution:** Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*, University of Toronto.
