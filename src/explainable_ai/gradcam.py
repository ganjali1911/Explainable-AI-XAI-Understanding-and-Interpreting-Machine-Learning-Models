"""Grad-CAM (Gradient-weighted Class Activation Mapping) for CNN image explainability."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute class-discriminative spatial heat maps for a target convolutional layer.

    Uses a forward hook paired with a tensor gradient hook on the forward activation output,
    avoiding PyTorch's deprecated `register_backward_hook` API.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(target_layer, nn.Module):
            raise TypeError("target_layer must be a torch.nn.Module")

        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, _module: nn.Module, _inputs, output: torch.Tensor) -> None:
        self.activations = output.detach()
        if output.requires_grad:

            def _save_grad(grad: torch.Tensor) -> None:
                self.gradients = grad.detach()

            output.register_hook(_save_grad)

    def remove_hooks(self) -> None:
        """Remove registered forward hooks to prevent memory leaks."""
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Generate a normalized [0, 1] Grad-CAM heat map resized to the input spatial shape.

        Returns:
            heatmap: 2D NumPy array of shape (H, W) normalized to [0, 1].
            chosen_class: Integer class index explained.
            confidence: Softmax probability for `chosen_class`.
        """
        if input_tensor.ndim == 3:
            input_batch = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4:
            if input_tensor.shape[0] != 1:
                raise ValueError(
                    f"GradCAM.generate expects a single image (batch size 1), got {input_tensor.shape}."
                )
            input_batch = input_tensor
        else:
            raise ValueError(f"Expected 3D or 4D image tensor, got shape {input_tensor.shape}")

        device = next(self.model.parameters()).device
        input_batch = input_batch.to(device)
        if not any(p.requires_grad for p in self.model.parameters()):
            input_batch = input_batch.detach().requires_grad_(True)

        height, width = int(input_batch.shape[2]), int(input_batch.shape[3])
        was_training = self.model.training
        self.activations = None
        self.gradients = None

        try:
            self.model.eval()
            with torch.enable_grad():
                logits = self.model(input_batch)
                probs = F.softmax(logits, dim=1)

                if target_class is None:
                    chosen_class = int(logits.argmax(dim=1).item())
                else:
                    chosen_class = int(target_class)

                confidence = float(probs[0, chosen_class].item())
                self.model.zero_grad(set_to_none=True)
                target_score = logits[0, chosen_class]
                target_score.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError(
                    "Grad-CAM failed to capture activations or gradients from target_layer. "
                    "Ensure target_layer is executed during model.forward() and gradients are enabled."
                )

            # Global average pooling of gradients across spatial dimensions -> channel weights
            weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)
            cam = (weights * self.activations[0]).sum(dim=0)
            cam = F.relu(cam)

            # Bilinear interpolation to input image dimensions
            cam_resized = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

            cam_np = cam_resized.detach().cpu().numpy().astype(np.float32)
            max_val = float(cam_np.max())
            if max_val > 1e-12:
                cam_np = cam_np / max_val
            else:
                cam_np = np.zeros((height, width), dtype=np.float32)

            return np.clip(cam_np, 0.0, 1.0), chosen_class, confidence
        finally:
            self.model.train(was_training)


def find_correct_and_incorrect_examples(
    model: nn.Module,
    dataset,
    device: torch.device,
    max_samples: int = 500,
) -> dict[str, tuple[int, torch.Tensor, int, int, float] | None]:
    """Scan up to `max_samples` images to locate one correct and one incorrect prediction."""
    was_training = model.training
    model.eval()
    correct_sample = None
    incorrect_sample = None

    limit = min(len(dataset), max_samples)
    try:
        with torch.no_grad():
            for idx in range(limit):
                img, true_label = dataset[idx]
                logits = model(img.unsqueeze(0).to(device))
                probs = F.softmax(logits, dim=1)
                pred_label = int(logits.argmax(dim=1).item())
                confidence = float(probs[0, pred_label].item())

                if pred_label == int(true_label) and correct_sample is None:
                    correct_sample = (idx, img, int(true_label), pred_label, confidence)
                elif pred_label != int(true_label) and incorrect_sample is None:
                    incorrect_sample = (idx, img, int(true_label), pred_label, confidence)

                if correct_sample is not None and incorrect_sample is not None:
                    break
    finally:
        model.train(was_training)

    return {"correct": correct_sample, "incorrect": incorrect_sample}
