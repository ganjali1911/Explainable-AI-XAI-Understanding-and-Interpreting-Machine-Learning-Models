# XAI Methods Comparison

## Detailed Comparison Matrix

| Criterion | SHAP | LIME | PDP | ICE | Grad-CAM |
|---|---|---|---|---|---|
| **Purpose** | Fairly distribute prediction credit across features | Fit a local linear surrogate around one prediction | Measure average marginal feature effect | Visualize per-instance conditional curves | Localize image regions driving CNN class logits |
| **Explanation Type** | Post-hoc additive attribution | Post-hoc local surrogate | Post-hoc marginal curve | Post-hoc conditional curves | Post-hoc spatial gradient map |
| **Scope** | Global & Local | Local | Global | Global collection of local curves | Local (per image & class) |
| **Model Access** | Model-agnostic (KernelSHAP) / Model-specific (TreeSHAP) | Model-agnostic | Model-agnostic | Model-agnostic | Model-specific (CNNs) |
| **Data Types** | Tabular, Text, Images | Tabular, Text, Images | Tabular | Tabular | Images / spatial grids |
| **Main Outputs** | Summary dot/bar, Waterfall, Force | Local feature weights | 1D curve, 2D contour | Individual lines + PDP average | Spatial heat map & overlay |
| **Strengths** | Local accuracy & consistency axioms | Fast, intuitive, black-box API friendly | Simple global trend communication | Reveals heterogeneous subgroups | Intuitive visual CNN debugging |
| **Limitations** | Costly exact calculation; splits correlated credit | Perturbation randomness / instability | Averages hide heterogeneity; independence assumption | Clutter on large N; extrapolation | Coarse resolution; not causal proof |
| **Compute Cost** | Low (TreeSHAP) to High (KernelSHAP) | Moderate per sample | Low to Moderate | Low to Moderate | Very low (1 forward + 1 backward pass) |
| **Best Applications** | Clinical risk, credit audits, tabular ensembles | Customer-facing adverse notices, fraud triage | Pricing curves, policy trend checks | Interaction & subgroup discovery | Medical imaging QA, defect inspection |

## Why Tabular and Image Data Need Different Methods
- **Tabular features** carry standalone meaning (`MedInc`, `pclass`, `worst radius`), so per-column weights directly answer *"which variable mattered?"*
- **Image pixels** lack standalone semantic meaning; perturbations on single pixels break local structure. CNNs encode spatial parts in convolutional feature maps, making gradient-weighted activation maps (**Grad-CAM**) natural for vision.
