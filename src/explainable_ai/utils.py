"""Utility helpers for reproducibility, logging, paths, devices, and artifact saving."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import matplotlib.figure
import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(preferred: str | None = None):
    """Return the PyTorch device to use (CUDA if available unless CPU is forced)."""
    import torch

    if preferred is not None:
        normalized = preferred.strip().lower()
        if normalized == "cpu":
            return torch.device("cpu")
        if normalized in ("cuda", "gpu"):
            if torch.cuda.is_available():
                return torch.device("cuda")
            raise RuntimeError("CUDA/GPU requested, but no CUDA-capable device is available.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: Path | str) -> Path:
    """Ensure a directory exists and return it as a Path."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def setup_logger(name: str = "explainable_ai", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a console logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_figure(
    fig: matplotlib.figure.Figure,
    path: Path | str,
    dpi: int = 150,
    close: bool = False,
) -> Path:
    """Save a Matplotlib figure cleanly to disk and optionally close it."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return output_path


def _json_default(obj: Any) -> Any:
    """Convert NumPy or Path objects into JSON-serializable Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: dict[str, Any], path: Path | str) -> Path:
    """Write a dictionary to a formatted JSON file."""
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)
    return output_path
