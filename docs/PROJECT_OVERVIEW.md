# Project Overview

## Purpose
This repository provides a structured, beginner-friendly, and technically rigorous **Explainable AI (XAI)** portfolio project. It transforms exploratory notebooks and theoretical notes into a cohesive Python package, six educational Jupyter notebooks, reproducible CLI pipelines, automated tests, and thorough documentation.

## Objectives
1. Explain *why* machine learning transparency matters for trust, fairness, debugging, and regulation.
2. Demonstrate how black-box classifiers, regressors, and Convolutional Neural Networks can be audited post-hoc.
3. Implement four foundational XAI methods cleanly across tabular and computer vision modalities:
   - **SHAP** (Global + Local attributions on Breast Cancer Wisconsin)
   - **LIME** (Local surrogate explanations on Titanic Survival)
   - **PDP & ICE** (Global trends + subgroup trajectories on California Housing)
   - **Grad-CAM** (Spatial CNN heat maps on CIFAR-10)
4. Highlight methodological pitfalls (feature correlation, class-index mismatches, data leakage, model/dataset mismatches, and perturbation instability) and how to avoid them.

## End-to-End Workflow
```
docs/THEORY_AND_CONCEPTS.md + Notebook 01 (Foundation)
   ├── src/explainable_ai/ (Reusable data, preprocessing, training, XAI, visualization)
   ├── scripts/run_*.py    (Headless reproducible execution -> figures + JSON results)
   ├── notebooks/02..06    (Interactive educational walkthroughs)
   └── tests/              (Offline-safe pytest verification)
```
