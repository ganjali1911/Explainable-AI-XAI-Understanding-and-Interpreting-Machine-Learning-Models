# Explainable AI (XAI) Experimental Results & Analysis Report

All metrics, feature attributions, and visualizations reported below were generated directly by executing the project scripts (`scripts/run_all.py`) and Jupyter notebooks (`notebooks/01`–`06`) with `random_state=42`.

---

## 1. SHAP — Breast Cancer Wisconsin (Random Forest Classifier)

### Dataset Observations
- **Dataset:** Breast Cancer Wisconsin (Diagnostic) via `sklearn.datasets.load_breast_cancer()`
- **Size:** 569 samples, 30 continuous features, 0 missing values
- **Target Distribution:** `0 = malignant` (212 samples, 37.26%), `1 = benign` (357 samples, 62.74%)
- **Split:** Stratified 80/20 split (`455` train / `114` test)

### Model Evaluation
- **Model:** `RandomForestClassifier(n_estimators=100, random_state=42)`
- **Test Accuracy:** `95.61%` (`0.9561`)
- **Precision (benign / positive class):** `0.9589` (weighted: `0.9561`)
- **Recall (benign):** `0.9722` (weighted: `0.9561`)
- **F1-Score (benign):** `0.9655` (weighted: `0.9560`)
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[39, 3], [2, 70]]` (39/42 malignant and 70/72 benign correctly identified)

### Top Global Features (Class 1: `benign`, Mean `|SHAP|`)
1. `worst area` — `0.0669`
2. `worst concave points` — `0.0630`
3. `worst radius` — `0.0487`
4. `worst perimeter` — `0.0454`
5. `mean concave points` — `0.0414`
6. `mean concavity` — `0.0294`
7. `mean perimeter` — `0.0279`
8. `mean radius` — `0.0266`

### Local Prediction Explanation (Test Index `0`)
- **Actual Label:** `malignant` | **Predicted Label:** `malignant`
- **Model `P(benign)`:** `0.0000`
- **Baseline Expected Probability (`base_value`):** `0.6245`
- **Sum of SHAP Values:** `-0.6245` (reconstruction error `2.22e-16`, confirming exact local accuracy)
- **Top Local Drivers Pushing Away From Benign (Toward Malignant):**
  - `worst concave points = 0.1941` (`SHAP = -0.0940`)
  - `worst area = 1926.0` (`SHAP = -0.0811`)
  - `worst radius = 25.05` (`SHAP = -0.0557`)
  - `mean concave points = 0.1144` (`SHAP = -0.0551`)
  - `worst perimeter = 178.6` (`SHAP = -0.0513`)

### Main Observations
- Larger "worst" tumor size and boundary concavity metrics consistently reduce `P(benign)` (pushing predictions toward `malignant`).
- Explicit class-index verification prevented the original notebook's opposing class-direction statements and 3D slicing bug.

---

## 2. LIME — Titanic Survival (Gradient Boosting Classifier)

### Dataset Observations
- **Dataset:** Titanic Passenger Survival (`891` raw passengers)
- **Selected Features (7):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`
- **Split & Preprocessing:** Stratified 80/20 split (`712` train / `179` test) before fitting training-only median/mode imputation and ordinal encoding (`survival_rate_train = 38.34%`, `survival_rate_test = 38.55%`)

### Model Evaluation
- **Model:** `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)`
- **Test Accuracy:** `79.89%` (`0.7989`)
- **Precision (`Survived`):** `0.7895` (weighted: `0.7980`)
- **Recall (`Survived`):** `0.6522` (weighted: `0.7989`)
- **F1-Score (`Survived`):** `0.7143` (weighted: `0.7945`)
- **Confusion Matrix:** `[[98, 12], [24, 45]]`

### First Passenger Explanation (`test_index = 4`, Survived)
- **Actual:** `Survived` | **Predicted:** `Survived` (`P(Survived) = 62.49%`) | **Local Surrogate $R^2$:** `0.4967`
- **Profile:** `pclass=3rd Class`, `sex=female`, `age=28.5`, `sibsp=1`, `parch=0`, `fare=15.5`, `embarked=Q`
- **Top LIME Weights (Toward `Survived`):**
  - `sex=female`: `+0.3417`
  - `pclass=3rd Class`: `-0.2284`
  - `embarked=Q`: `+0.0689`
  - `14.45 < fare <= 31.00`: `+0.0666`

### Second Passenger Explanation (`test_index = 0`, Did Not Survive)
- **Actual:** `Did Not Survive` | **Predicted:** `Did Not Survive` (`P(Survived) = 9.38%`) | **Local Surrogate $R^2$:** `0.4882`
- **Profile:** `pclass=3rd Class`, `sex=male`, `age=24.0`, `sibsp=2`, `parch=0`, `fare=24.15`, `embarked=S`
- **Top LIME Weights (Toward `Survived`):**
  - `sex=male`: `-0.3476`
  - `pclass=3rd Class`: `-0.1940`
  - `14.45 < fare <= 31.00`: `+0.0710`
  - `embarked=S`: `-0.0511`

### Differences Between Local Explanations
- Both passengers traveled in 3rd Class (which pulled survival probability down by `-0.2284` and `-0.1940`), yet `sex=female` (`+0.3417`) lifted Passenger #4 above the survival threshold while `sex=male` (`-0.3476`) combined with `embarked=S` and `sibsp > 1` drove Passenger #0 down to `9.38%`.
- Moderate local surrogate $R^2$ values (~`0.49`) remind us that LIME is a linear approximation over a complex tree ensemble's local neighborhood.

---

## 3. PDP and ICE — California Housing (Gradient Boosting Regressor)

### Dataset Observations
- **Dataset:** California Housing (`20,640` census block groups, `8` features, `0` missing values)
- **Target:** `MedHouseVal` in **$100,000** units (`test_target_mean = 2.0550`, i.e. `$205,500`)
- **Split:** 80/20 split (`16,512` train / `4,128` test)

### Model Performance
- **Model:** `GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)`
- **MAE:** `0.3716` (~`$37,164`)
- **RMSE:** `0.5422` (~`$54,222`)
- **$R^2$:** `0.7756`

### Key PDP & ICE Findings
- **`MedInc` Relationship:** Across the 1%–99% income grid (`1.60` to `7.31`, i.e., `$16k`–`$73.1k`), average predicted house value increases monotonically from `1.2895` (`$128,953`) to `3.6002` (`$360,022`), confirming median income as the primary positive global driver.
- **`HouseAge` Relationship:** Across `8.0` to `52.0` years, average predicted value varies mildly between `1.9698` and `2.2406`, far weaker than `MedInc`.
- **2D Interaction (`MedInc` vs `HouseAge`):** Joint partial dependence spans `1.2492` to `3.8813`, showing higher predicted prices when high median income coincides with older established neighborhoods.
- **ICE Observations (`200` sampled districts):** Individual ICE trajectories slope upward with `MedInc` across districts, while vertical offsets of `~1.0–2.5` (`$100k–$250k`) across curves reflect strong baseline differences from location (`Latitude`, `Longitude`) and housing stock.

---

## 4. Grad-CAM — CIFAR-10 Image Classification (`CIFAR10CNN`)

### Model & Training Configuration
- **Architecture:** `CIFAR10CNN` (3 convolutional blocks `3→32→64→128` with `BatchNorm2d`, non-inplace `ReLU`, `MaxPool2d`, plus 2-layer MLP head for 10 CIFAR-10 classes; `620,810` total parameters)
- **Target Layer:** `conv3` (`8×8` feature map upsampled bilinearly to `32×32`)
- **Dataset:** CIFAR-10 (`50,000` train / `10,000` test, `32×32` RGB, 10 classes)
- **Training:** `5` epochs, `batch_size=64`, `Adam(lr=1e-3, weight_decay=1e-4)` on CPU

### Model Evaluation (10,000 Test Images)
- **Test Accuracy:** `72.72%` (`0.7272`) | **Weighted Precision:** `0.7286` | **Weighted F1:** `0.7236`
- **Strongest Classes (F1):** `ship` (`0.85`), `automobile` (`0.83`), `truck` (`0.81`), `frog` (`0.78`), `horse` (`0.78`)
- **Most Challenging Classes (F1):** `cat` (`0.50`, often confused with `dog`: 257/1000) and `bird` (`0.61`)

### Heat-Map & Correct vs Incorrect Comparison
- **Evaluated Samples:**
  - Sample `#0` (`cat` → `cat`, `64.93%` confidence, **Correct**)
  - Sample `#1` (`ship` → `ship`, `98.08%` confidence, **Correct**)
  - Sample `#2` (`ship` → `ship`, `76.48%` confidence, **Correct**)
  - Sample `#3` (`airplane` → `ship`, `51.30%` confidence, **Incorrect**)
- **Observation:** On the correctly predicted `cat` (Sample `#0`), Grad-CAM highlights the central animal silhouette; on the misclassified `airplane` predicted as `ship` (Sample `#3`), the model's `conv3` activation focuses across the elongated blue-bordered fuselage/sky contrast that resembles a vessel hull on water—illustrating how Grad-CAM helps diagnose visual class confusion without assuming every error is purely background noise.

---

## Overall Project Conclusion

Implementing **SHAP**, **LIME**, **PDP/ICE**, and **Grad-CAM** within a unified, reproducible architecture demonstrates that no single explanation technique covers every ML problem. Tree-based SHAP excels at exact global and local tabular audits; LIME offers fast model-agnostic local surrogates; PDP and ICE expose global marginal trends and subgroup heterogeneity; and Grad-CAM reveals spatial image evidence inside CNNs. Together with thorough data hygiene, class-index verification, and honest reporting of limitations, these tools make complex models transparent, debuggable, and accountable.
