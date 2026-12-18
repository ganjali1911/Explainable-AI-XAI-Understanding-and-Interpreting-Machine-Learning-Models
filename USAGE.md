# Usage Guide

This beginner-friendly guide walks you through setting up Python, installing dependencies, launching the Jupyter notebooks, running the Python scripts, and finding generated plots and reports.

---

## 1. System Requirements
- **Operating System:** Windows 10/11, macOS, or Linux
- **Python:** Python **3.10, 3.11, or 3.12** (tested on Python 3.12)
- **RAM:** 4 GB minimum (8 GB+ recommended for CIFAR-10 training)
- **GPU:** Optional (NVIDIA CUDA speeds up CIFAR-10 training; CPU execution is fully supported)
- **Disk Space:** ~1.5 GB (for PyTorch, dependencies, and CIFAR-10 dataset cache)

---

## 2. Installing Python & Opening the Project

1. Download Python 3.10+ from [python.org](https://www.python.org/downloads/) (on Windows, check **"Add Python to PATH"** during installation).
2. Clone the repository (or navigate to the project folder):
   ```bash
   git clone <repository-url>
   cd Explainable-AI-Model-Explainability
   ```
3. Optional — open in VS Code:
   ```bash
   code .
   ```

---

## 3. Creating & Activating a Virtual Environment

Create a virtual environment inside the repository root:

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

---

## 4. Installing Dependencies

Upgrade `pip` and install all required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## 5. Datasets & Caching

- **Breast Cancer Wisconsin:** Bundled offline inside `scikit-learn` (no download needed).
- **Titanic:** Loaded via `seaborn` on first run and cached to `data/raw/titanic.csv`.
- **California Housing:** Downloaded on first run by `scikit-learn` to `~/scikit_learn_data`.
- **CIFAR-10:** Downloaded (~170 MB) on first run by `torchvision` into `data/raw/`.

---

## 6. Running the Jupyter Notebooks

Launch JupyterLab or classic Jupyter Notebook:

```bash
jupyter lab
```
*(or `jupyter notebook`)*

Execute the six notebooks in order inside `notebooks/`:
1. `01_Introduction_to_Explainable_AI.ipynb` — Concepts, taxonomy, and project roadmap
2. `02_SHAP_Model_Explainability.ipynb` — Breast Cancer Random Forest + SHAP
3. `03_LIME_Model_Explainability.ipynb` — Titanic Gradient Boosting + LIME
4. `04_PDP_and_ICE_Analysis.ipynb` — California Housing Gradient Boosting + PDP & ICE
5. `05_GradCAM_Image_Explainability.ipynb` — CIFAR-10 CNN + Grad-CAM
6. `06_XAI_Methods_Comparison.ipynb` — Synthesis and cross-method comparison

---

## 7. Running Individual Python Scripts

You can run each experiment directly from the terminal without opening Jupyter:

```bash
python scripts/run_shap.py
python scripts/run_lime.py
python scripts/run_pdp.py
python scripts/run_gradcam.py
```

### Grad-CAM CPU vs GPU Options
- **Quick CPU run (3 epochs on 10,000 images):**
  ```bash
  python scripts/run_gradcam.py --device cpu --epochs 3 --max-train-samples 10000
  ```
- **Full training (e.g., 5 or 10 epochs on all 50,000 images):**
  ```bash
  python scripts/run_gradcam.py --epochs 5
  ```
- **Reuse saved checkpoint (`models/cifar10_cnn.pt`) without retraining:**
  ```bash
  python scripts/run_gradcam.py --reuse-checkpoint
  ```

---

## 8. Running the Complete Project & Tests

Run all four XAI pipelines in sequence:
```bash
python scripts/run_all.py
```
Or run a subset:
```bash
python scripts/run_all.py --methods shap lime pdp
```

Run automated unit tests (offline-safe):
```bash
pytest
```

---

## 9. Where Outputs Are Stored

- **Figures:** `reports/figures/shap/`, `reports/figures/lime/`, `reports/figures/pdp/`, `reports/figures/gradcam/`
- **JSON Metric Summaries:** `reports/results/` (`shap_results.json`, `lime_results.json`, `pdp_results.json`, `gradcam_results.json`, `all_results_summary.json`)
- **Saved CNN Model:** `models/cifar10_cnn.pt`
- **Written Analysis Report:** `reports/analysis_report.md`

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) if you encounter any environment or dataset errors.
