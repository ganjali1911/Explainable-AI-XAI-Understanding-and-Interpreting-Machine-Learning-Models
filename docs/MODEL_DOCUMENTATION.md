# Model Documentation

## 1. Random Forest Classifier (`shap` experiment)
- **Class:** `sklearn.ensemble.RandomForestClassifier`
- **Key Parameters:** `n_estimators=100`, `max_depth=None`, `random_state=42`
- **Task:** Binary classification (`malignant` vs `benign`) on Breast Cancer Wisconsin.
- **Why Chosen:** Ensemble of decision trees achieves strong accuracy while enabling exact, fast `TreeSHAP` computation.

## 2. Gradient Boosting Classifier (`lime` experiment)
- **Class:** `sklearn.ensemble.GradientBoostingClassifier`
- **Key Parameters:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `random_state=42`
- **Task:** Binary classification (`Did Not Survive` vs `Survived`) on Titanic.
- **Why Chosen:** Sequential boosted trees provide non-linear decision boundaries treated as a black box by `LimeTabularExplainer`.

## 3. Gradient Boosting Regressor (`pdp` experiment)
- **Class:** `sklearn.ensemble.GradientBoostingRegressor`
- **Key Parameters:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `random_state=42`
- **Task:** Regression predicting `MedHouseVal` (`$100,000`s) on California Housing.
- **Evaluation Metrics:** MAE, RMSE, and R².

## 4. `CIFAR10CNN` (`gradcam` experiment)
- **Class:** `explainable_ai.model_training.CIFAR10CNN`
- **Architecture:**
  - Block 1: `Conv2d(3→32, 3×3, pad=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2)` (`32×32 → 16×16`)
  - Block 2: `Conv2d(32→64, 3×3, pad=1)` → `BatchNorm2d(64)` → `ReLU` → `MaxPool2d(2)` (`16×16 → 8×8`)
  - Block 3: `Conv2d(64→128, 3×3, pad=1)` → `BatchNorm2d(128)` → `ReLU` → `MaxPool2d(2)` (`8×8 → 4×4`)
  - Classifier: `Flatten` (`2048`) → `Dropout(0.3)` → `Linear(2048→256)` → `ReLU` → `Dropout(0.3)` → `Linear(256→10)`
- **Target Grad-CAM Layer:** `model.conv3` (`8×8` spatial resolution before `pool3`).
- **Training Configuration:** `CrossEntropyLoss`, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=64`, configurable epochs (`5` default in `run_gradcam.py`, `3` quick mode, `10` in `GradCAMConfig`).
- **Why Replaced ResNet18:** Pretrained ImageNet ResNet18 outputs 1,000 ImageNet classes for `224×224` images and cannot be directly indexed by CIFAR-10's 10 labels without retraining its head. `CIFAR10CNN` trains cleanly on `32×32` CIFAR-10 and matches the 10-class label space natively.
