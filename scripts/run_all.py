"""Orchestrator entry point to run one or all Explainable AI experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.config import RESULTS_DIR
from explainable_ai.utils import save_json, setup_logger
from scripts.run_gradcam import run_gradcam_experiment
from scripts.run_lime import run_lime_experiment
from scripts.run_pdp import run_pdp_experiment
from scripts.run_shap import run_shap_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one or all Explainable AI experiments (SHAP, LIME, PDP, Grad-CAM)."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["shap", "lime", "pdp", "gradcam"],
        choices=["shap", "lime", "pdp", "gradcam"],
        help="Which XAI experiments to execute (default: all four).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--gradcam-epochs",
        type=int,
        default=5,
        help="Training epochs for CIFAR10CNN in the Grad-CAM experiment.",
    )
    parser.add_argument(
        "--gradcam-max-train",
        type=int,
        default=None,
        help="Optional subset size of CIFAR-10 training data for faster CPU runs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda", "gpu"],
        help="Device override for PyTorch Grad-CAM.",
    )
    parser.add_argument(
        "--reuse-gradcam-checkpoint",
        action="store_true",
        help="Load existing models/cifar10_cnn.pt if present instead of retraining.",
    )
    args = parser.parse_args()

    logger = setup_logger("run_all")
    all_summaries: dict[str, dict] = {}

    if "shap" in args.methods:
        logger.info("=== Running SHAP Experiment ===")
        all_summaries["shap"] = run_shap_experiment(seed=args.seed)

    if "lime" in args.methods:
        logger.info("=== Running LIME Experiment ===")
        all_summaries["lime"] = run_lime_experiment(seed=args.seed)

    if "pdp" in args.methods:
        logger.info("=== Running PDP & ICE Experiment ===")
        all_summaries["pdp"] = run_pdp_experiment(seed=args.seed)

    if "gradcam" in args.methods:
        logger.info("=== Running Grad-CAM Experiment ===")
        all_summaries["gradcam"] = run_gradcam_experiment(
            seed=args.seed,
            epochs=args.gradcam_epochs,
            max_train_samples=args.gradcam_max_train,
            device_pref=args.device,
            reuse_checkpoint=args.reuse_gradcam_checkpoint,
        )

    save_json(all_summaries, RESULTS_DIR / "all_results_summary.json")
    logger.info("Completed requested XAI experiments: %s", ", ".join(args.methods))


if __name__ == "__main__":
    main()
