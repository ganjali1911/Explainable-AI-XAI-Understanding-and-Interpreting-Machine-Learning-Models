"""Executable script for the Grad-CAM CIFAR-10 CNN explainability experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.config import GRADCAM_FIGURES_DIR, GradCAMConfig, MODELS_DIR, RAW_DATA_DIR, RESULTS_DIR
from explainable_ai.data_loader import load_cifar10_data
from explainable_ai.evaluation import evaluate_classification
from explainable_ai.gradcam import GradCAM, find_correct_and_incorrect_examples
from explainable_ai.model_training import (
    CIFAR10CNN,
    evaluate_cifar10_model,
    load_torch_checkpoint,
    save_torch_checkpoint,
    train_cifar10_cnn,
)
from explainable_ai.utils import ensure_dir, get_device, save_json, set_seed, setup_logger
from explainable_ai.visualization import (
    plot_confusion_matrix,
    plot_gradcam_correct_vs_incorrect,
    plot_gradcam_single,
)


def run_gradcam_experiment(
    seed: int = 42,
    epochs: int = 5,
    batch_size: int = 64,
    max_train_samples: int | None = None,
    device_pref: str | None = None,
    data_dir: Path = RAW_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = GRADCAM_FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
    reuse_checkpoint: bool = False,
) -> dict:
    """Train or load CIFAR10CNN, evaluate on CIFAR-10 test set, and generate Grad-CAM outputs."""
    logger = setup_logger("run_gradcam")
    set_seed(seed)
    ensure_dir(figures_dir)
    ensure_dir(results_dir)
    ensure_dir(models_dir)

    cfg = GradCAMConfig(
        random_state=seed,
        epochs=epochs,
        batch_size=batch_size,
        max_train_samples=max_train_samples,
    )
    device = get_device(device_pref)
    logger.info("Using device: %s", device)

    train_dataset, test_dataset, class_names = load_cifar10_data(
        data_dir=data_dir,
        download=True,
        mean=cfg.cifar10_mean,
        std=cfg.cifar10_std,
        augment_train=True,
    )
    logger.info(
        "Loaded CIFAR-10: train=%d, test=%d, classes=%d",
        len(train_dataset),
        len(test_dataset),
        len(class_names),
    )

    ckpt_path = models_dir / cfg.model_filename
    if reuse_checkpoint and ckpt_path.exists():
        model = CIFAR10CNN(num_classes=len(class_names)).to(device)
        model, ckpt_meta = load_torch_checkpoint(model, ckpt_path, device)
        history = ckpt_meta.get("history", {})
        logger.info("Loaded existing checkpoint from %s", ckpt_path)
    else:
        model, history = train_cifar10_cnn(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            device=device,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            max_train_samples=cfg.max_train_samples,
            num_workers=cfg.num_workers,
            random_state=cfg.random_state,
            logger=logger,
        )
        save_torch_checkpoint(
            model,
            ckpt_path,
            metadata={
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "max_train_samples": cfg.max_train_samples,
                "history": history,
                "class_names": list(class_names),
            },
        )
        logger.info("Saved trained CIFAR10CNN checkpoint to %s", ckpt_path)

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    y_true, y_pred, test_acc = evaluate_cifar10_model(model, test_loader, device)
    metrics = evaluate_classification(y_true, y_pred, class_names=class_names)
    logger.info("CIFAR-10 Test Accuracy: %.2f%%", test_acc * 100)

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        title="CIFAR10CNN Confusion Matrix (CIFAR-10 Test Set)",
        save_path=figures_dir / "gradcam_confusion_matrix.png",
    )

    sample_summaries: list[dict] = []
    with GradCAM(model, target_layer=model.conv3) as cam:
        for sample_idx in cfg.sample_indices:
            img_tensor, true_idx = test_dataset[sample_idx]
            heatmap, pred_idx, conf = cam.generate(img_tensor)
            true_name = class_names[int(true_idx)]
            pred_name = class_names[int(pred_idx)]
            plot_gradcam_single(
                img_tensor,
                heatmap,
                true_label=true_name,
                pred_label=pred_name,
                confidence=conf,
                mean=cfg.cifar10_mean,
                std=cfg.cifar10_std,
                title=f"Grad-CAM — CIFAR-10 Test Sample #{sample_idx}",
                save_path=figures_dir / f"gradcam_sample_{sample_idx}.png",
            )
            sample_summaries.append(
                {
                    "test_index": int(sample_idx),
                    "true_label": true_name,
                    "predicted_label": pred_name,
                    "confidence": float(conf),
                    "correct": bool(true_idx == pred_idx),
                }
            )

        pair = find_correct_and_incorrect_examples(model, test_dataset, device, max_samples=500)
        correct_entry = None
        incorrect_entry = None

        if pair["correct"] is not None:
            idx_c, img_c, true_c, pred_c, conf_c = pair["correct"]
            hm_c, _, _ = cam.generate(img_c, target_class=pred_c)
            correct_entry = {
                "test_index": idx_c,
                "image": img_c,
                "heatmap": hm_c,
                "true_label": class_names[true_c],
                "pred_label": class_names[pred_c],
                "confidence": conf_c,
            }

        if pair["incorrect"] is not None:
            idx_i, img_i, true_i, pred_i, conf_i = pair["incorrect"]
            hm_i, _, _ = cam.generate(img_i, target_class=pred_i)
            incorrect_entry = {
                "test_index": idx_i,
                "image": img_i,
                "heatmap": hm_i,
                "true_label": class_names[true_i],
                "pred_label": class_names[pred_i],
                "confidence": conf_i,
            }

        if correct_entry is not None:
            plot_gradcam_correct_vs_incorrect(
                correct_entry,
                incorrect_entry,
                mean=cfg.cifar10_mean,
                std=cfg.cifar10_std,
                save_path=figures_dir / "gradcam_correct_vs_incorrect.png",
            )

    plt.close("all")

    summary = {
        "dataset": {
            "name": "CIFAR-10",
            "train_samples": int(len(train_dataset)),
            "test_samples": int(len(test_dataset)),
            "class_names": list(class_names),
            "image_shape": [3, 32, 32],
        },
        "model": {
            "type": "CIFAR10CNN",
            "target_layer": "conv3",
            "total_parameters": int(sum(p.numel() for p in model.parameters())),
            "epochs_configured": cfg.epochs,
            "batch_size": cfg.batch_size,
            "max_train_samples": cfg.max_train_samples,
            "device": str(device),
            "checkpoint_path": str(ckpt_path),
        },
        "training_history": history,
        "metrics": metrics,
        "sample_gradcam": sample_summaries,
        "correct_vs_incorrect": {
            "correct": (
                {
                    "test_index": correct_entry["test_index"],
                    "true_label": correct_entry["true_label"],
                    "predicted_label": correct_entry["pred_label"],
                    "confidence": correct_entry["confidence"],
                }
                if correct_entry
                else None
            ),
            "incorrect": (
                {
                    "test_index": incorrect_entry["test_index"],
                    "true_label": incorrect_entry["true_label"],
                    "predicted_label": incorrect_entry["pred_label"],
                    "confidence": incorrect_entry["confidence"],
                }
                if incorrect_entry
                else None
            ),
        },
    }

    save_json(summary, results_dir / "gradcam_results.json")
    logger.info("Saved Grad-CAM figures to %s and results to %s", figures_dir, results_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grad-CAM CIFAR-10 XAI experiment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", "gpu"])
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=GRADCAM_FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--reuse-checkpoint", action="store_true")
    args = parser.parse_args()

    run_gradcam_experiment(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        device_pref=args.device,
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        figures_dir=args.figures_dir,
        results_dir=args.results_dir,
        reuse_checkpoint=args.reuse_checkpoint,
    )


if __name__ == "__main__":
    main()
