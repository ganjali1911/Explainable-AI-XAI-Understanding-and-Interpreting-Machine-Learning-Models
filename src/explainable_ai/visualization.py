"""Reusable visualization helpers across SHAP, LIME, PDP/ICE, and Grad-CAM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explainable_ai.preprocessing import denormalize_image_tensor
from explainable_ai.utils import save_figure


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a labelled confusion matrix heatmap."""
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=10,
            )

    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_shap_summary_dot(
    sv: np.ndarray,
    X_data: pd.DataFrame,
    title: str = "SHAP Summary Plot (Class 1: Benign)",
    max_display: int = 12,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Render and optionally save a SHAP beeswarm/dot summary plot."""
    import shap

    plt.close("all")
    shap.summary_plot(sv, X_data, plot_type="dot", max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(10, 7)
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_shap_summary_bar(
    sv: np.ndarray,
    X_data: pd.DataFrame,
    title: str = "SHAP Global Feature Importance (Mean |SHAP|)",
    max_display: int = 12,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Render and optionally save a SHAP bar importance plot."""
    import shap

    plt.close("all")
    shap.summary_plot(sv, X_data, plot_type="bar", max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(10, 6.5)
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_shap_waterfall(
    explanation,
    title: str = "SHAP Waterfall Plot",
    max_display: int = 12,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Render and optionally save a SHAP waterfall plot for one observation."""
    import shap

    plt.close("all")
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(11, 6.5)
    plt.title(title, fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_shap_force(
    base_value: float,
    sv_row: np.ndarray,
    feature_row: pd.Series,
    feature_names: Sequence[str],
    title: str = "SHAP Force Plot",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Render and optionally save a static matplotlib SHAP force plot."""
    import shap

    plt.close("all")
    fig = shap.force_plot(
        base_value=float(base_value),
        shap_values=np.asarray(sv_row, dtype=float),
        features=feature_row,
        feature_names=list(feature_names),
        matplotlib=True,
        show=False,
    )
    if fig is None:
        fig = plt.gcf()
    fig.set_size_inches(16, 3.6)
    plt.title(title, fontsize=12, fontweight="bold", pad=32)
    plt.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_lime_explanation(
    explanation,
    label: int = 1,
    title: str = "LIME Local Feature Contributions",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a horizontal bar chart of LIME local feature weights for one prediction."""
    pairs = explanation.as_list(label=label)
    # Sort by absolute magnitude so top contributors appear at the top
    pairs = sorted(pairs, key=lambda item: abs(item[1]))
    labels = [item[0] for item in pairs]
    weights = [item[1] for item in pairs]
    colors = ["#2e8b57" if w >= 0 else "#c0392b" for w in weights]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, weights, color=colors, alpha=0.88, edgecolor="black", linewidth=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("LIME Local Weight (Impact on Survival Probability)", fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_lime_comparison(
    weights_a: list[tuple[str, float]],
    weights_b: list[tuple[str, float]],
    label_a: str,
    label_b: str,
    title: str = "LIME Local Feature Weights Comparison",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Compare LIME feature contributions side by side for two passengers."""
    map_a = dict(weights_a)
    map_b = dict(weights_b)
    all_conditions = sorted(
        set(map_a.keys()) | set(map_b.keys()),
        key=lambda cond: max(abs(map_a.get(cond, 0.0)), abs(map_b.get(cond, 0.0))),
        reverse=True,
    )
    vals_a = [map_a.get(cond, 0.0) for cond in all_conditions]
    vals_b = [map_b.get(cond, 0.0) for cond in all_conditions]

    x = np.arange(len(all_conditions))
    width = 0.36
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width / 2, vals_a, width, label=label_a, color="#2b6cb0", alpha=0.88)
    ax.bar(x + width / 2, vals_b, width, label=label_b, color="#dd6b20", alpha=0.88)

    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(all_conditions, rotation=28, ha="right", fontsize=9.5)
    ax.set_ylabel("LIME Weight (Contribution Toward Survived)", fontsize=11)
    ax.set_xlabel("Local Feature Conditions", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_pdp_single(
    pdp_result: dict[str, Any],
    xlabel: str,
    ylabel: str = "Predicted MedHouseVal ($100,000s)",
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a 1D Partial Dependence curve with clear units and labels."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(pdp_result["grid_values"], pdp_result["average"], color="#1f77b4", linewidth=2.5)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(
        title or f"Partial Dependence Plot: {pdp_result['feature']}",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_pdp_multiple(
    model,
    X_train: pd.DataFrame,
    features: Sequence[str],
    title: str = "Partial Dependence Plots Across Multiple Housing Features",
    grid_resolution: int = 50,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a clean 2x2 grid of 1D PDPs for named features."""
    from sklearn.inspection import PartialDependenceDisplay

    n_feats = len(features)
    ncols = 2
    nrows = int(np.ceil(n_feats / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.8 * nrows))
    axes_flat = np.asarray(axes).ravel()[:n_feats]

    PartialDependenceDisplay.from_estimator(
        model,
        X_train,
        features=list(features),
        grid_resolution=grid_resolution,
        method="brute",
        ax=axes_flat,
    )
    for ax in axes_flat:
        ax.set_ylabel("Predicted MedHouseVal ($100k)", fontsize=10)
        ax.grid(True, alpha=0.25)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_pdp_2d(
    model,
    X_train: pd.DataFrame,
    feature_pair: tuple[str, str],
    grid_resolution: int = 25,
    title: str = "2D Partial Dependence Plot: MedInc vs HouseAge",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a 2D PDP contour/heatmap showing interaction between two features."""
    from sklearn.inspection import PartialDependenceDisplay

    fig, ax = plt.subplots(figsize=(9, 6.5))
    PartialDependenceDisplay.from_estimator(
        model,
        X_train,
        features=[tuple(feature_pair)],
        grid_resolution=grid_resolution,
        method="brute",
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_ice_with_pdp(
    ice_result: dict[str, Any],
    xlabel: str = "Median Income (MedInc, $10,000s)",
    ylabel: str = "Predicted MedHouseVal ($100,000s)",
    title: str = "ICE & PDP Plot: Median Income vs Predicted House Value",
    max_lines: int = 80,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot individual ICE curves alongside the global PDP average curve."""
    grid = ice_result["grid_values"]
    individual = ice_result["individual"]
    average = ice_result["average"]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    n_plot = min(max_lines, individual.shape[0])
    for idx in range(n_plot):
        ax.plot(
            grid,
            individual[idx],
            color="steelblue",
            alpha=0.22,
            linewidth=0.9,
            label="Individual Houses (ICE)" if idx == 0 else None,
        )
    ax.plot(
        grid,
        average,
        color="#d62728",
        linewidth=3.0,
        label="Average Trend (PDP)",
    )
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_gradcam_single(
    image_tensor,
    heatmap: np.ndarray,
    true_label: str,
    pred_label: str,
    confidence: float,
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Display original CIFAR-10 image, Grad-CAM heat map, and blended overlay side by side."""
    orig_img = denormalize_image_tensor(image_tensor, mean=mean, std=std)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))

    axes[0].imshow(orig_img)
    axes[0].set_title(f"Original\nActual: {true_label}", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM Heat Map", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(orig_img)
    axes[2].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    status = "Correct" if true_label == pred_label else "Incorrect"
    axes[2].set_title(
        f"Overlay ({status})\nPredicted: {pred_label} ({confidence:.1%})",
        fontsize=11,
        fontweight="bold",
    )
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_gradcam_correct_vs_incorrect(
    correct_entry: dict[str, Any],
    incorrect_entry: dict[str, Any] | None,
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Compare a correctly classified and an incorrectly classified CIFAR-10 Grad-CAM example."""
    rows = 2 if incorrect_entry is not None else 1
    fig, axes = plt.subplots(rows, 3, figsize=(12.5, 4.3 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    entries = [("CORRECT", "green", correct_entry)]
    if incorrect_entry is not None:
        entries.append(("INCORRECT", "crimson", incorrect_entry))

    for row_idx, (tag, color, entry) in enumerate(entries):
        orig_img = denormalize_image_tensor(entry["image"], mean=mean, std=std)
        heatmap = entry["heatmap"]

        axes[row_idx, 0].imshow(orig_img)
        axes[row_idx, 0].set_title(
            f"{tag} Prediction\nActual: {entry['true_label']}",
            fontsize=11,
            fontweight="bold",
            color=color,
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
        axes[row_idx, 1].set_title("Grad-CAM Heat Map", fontsize=11, fontweight="bold")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(orig_img)
        axes[row_idx, 2].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[row_idx, 2].set_title(
            f"Overlay\nPredicted: {entry['pred_label']} ({entry['confidence']:.1%})",
            fontsize=11,
            fontweight="bold",
        )
        axes[row_idx, 2].axis("off")

    fig.suptitle(
        "Grad-CAM Comparison: Correct vs Incorrect CIFAR-10 Predictions",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig
