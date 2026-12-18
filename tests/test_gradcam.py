"""Offline unit tests for Grad-CAM using a synthetic CNN and synthetic image tensors."""

import numpy as np
import torch
import torch.nn as nn

from explainable_ai.gradcam import GradCAM
from explainable_ai.model_training import CIFAR10CNN


def test_cifar10_cnn_output_dimensions():
    model = CIFAR10CNN(num_classes=10)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    assert out.shape == (4, 10)


def test_gradcam_output_shape_normalization_and_cleanup():
    torch.manual_seed(42)
    model = CIFAR10CNN(num_classes=10)
    img = torch.randn(1, 3, 32, 32)

    with GradCAM(model, target_layer=model.conv3) as cam:
        heatmap, pred_class, confidence = cam.generate(img)

    assert heatmap.shape == (32, 32)
    assert heatmap.dtype == np.float32
    assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
    assert 0 <= pred_class < 10
    assert 0.0 <= confidence <= 1.0
    assert cam._forward_handle is None


def test_gradcam_handles_zero_activations_without_nan():
    """Verify zero-valued activation maps produce an all-zero heatmap instead of NaNs."""

    class ZeroConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            nn.init.zeros_(self.conv.weight)
            nn.init.zeros_(self.conv.bias)
            self.fc = nn.Linear(4 * 16 * 16, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv(x)
            return self.fc(torch.flatten(x, 1))

    model = ZeroConvNet()
    img = torch.randn(3, 16, 16)
    with GradCAM(model, target_layer=model.conv) as cam:
        heatmap, pred_class, _ = cam.generate(img, target_class=1)

    assert pred_class == 1
    assert heatmap.shape == (16, 16)
    assert not np.isnan(heatmap).any()
    assert np.allclose(heatmap, 0.0)


def test_gradcam_works_inside_caller_no_grad_context():
    model = CIFAR10CNN(num_classes=10)
    img = torch.randn(3, 32, 32)
    with torch.no_grad():
        with GradCAM(model, target_layer=model.conv3) as cam:
            heatmap, _, _ = cam.generate(img)
    assert heatmap.shape == (32, 32)
