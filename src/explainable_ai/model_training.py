"""Model definitions, training routines, and checkpoint management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
)


def train_random_forest(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    n_estimators: int = 100,
    max_depth: int | None = None,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a Random Forest classifier for tabular classification (SHAP experiment)."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting_classifier(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    random_state: int = 42,
) -> GradientBoostingClassifier:
    """Train a Gradient Boosting classifier for tabular classification (LIME experiment)."""
    model = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting_regressor(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    random_state: int = 42,
) -> GradientBoostingRegressor:
    """Train a Gradient Boosting regressor for tabular regression (PDP/ICE experiment)."""
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset

    class CIFAR10CNN(nn.Module):
        """Compact 3-block Convolutional Neural Network tailored for 32x32 CIFAR-10 images.

        Uses non-inplace ReLU activations so Grad-CAM backward hooks capture clean gradients
        on `self.conv3` without autograd inplace-modification errors.
        """

        def __init__(self, num_classes: int = 10, dropout: float = 0.3) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.relu1 = nn.ReLU(inplace=False)
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32 -> 16

            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(64)
            self.relu2 = nn.ReLU(inplace=False)
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16 -> 8

            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(128)
            self.relu3 = nn.ReLU(inplace=False)
            self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 8 -> 4

            self.dropout = nn.Dropout(p=dropout)
            self.fc1 = nn.Linear(128 * 4 * 4, 256)
            self.relu_fc = nn.ReLU(inplace=False)
            self.fc2 = nn.Linear(256, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
            x = torch.flatten(x, 1)
            x = self.dropout(x)
            x = self.relu_fc(self.fc1(x))
            x = self.dropout(x)
            return self.fc2(x)

except ImportError:  # pragma: no cover

    class CIFAR10CNN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required to instantiate CIFAR10CNN.")


def train_cifar10_cnn(
    train_dataset,
    test_dataset,
    device,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    random_state: int = 42,
    logger=None,
) -> tuple[CIFAR10CNN, dict[str, list[float]]]:
    """Train CIFAR10CNN on CIFAR-10 and record per-epoch loss and accuracy history."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset

    rng = np.random.default_rng(random_state)

    if max_train_samples is not None and max_train_samples < len(train_dataset):
        indices = rng.choice(len(train_dataset), size=max_train_samples, replace=False).tolist()
        train_ds = Subset(train_dataset, indices)
    else:
        train_ds = train_dataset

    if max_test_samples is not None and max_test_samples < len(test_dataset):
        test_indices = np.arange(max_test_samples).tolist()
        test_ds = Subset(test_dataset, test_indices)
    else:
        test_ds = test_dataset

    generator = torch.Generator()
    generator.manual_seed(random_state)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = CIFAR10CNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "test_accuracy": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # Evaluate on test loader without updating gradients
        _, _, test_acc = evaluate_cifar10_model(model, test_loader, device)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["test_accuracy"].append(test_acc)

        if logger is not None:
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | train_acc=%.2f%% | test_acc=%.2f%%",
                epoch,
                epochs,
                train_loss,
                train_acc * 100,
                test_acc * 100,
            )

    return model, history


def evaluate_cifar10_model(model, data_loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    """Run evaluation on a PyTorch DataLoader and return (y_true, y_pred, accuracy)."""
    import torch

    model.eval()
    all_true: list[int] = []
    all_pred: list[int] = []
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_pred.extend(preds.tolist())
            all_true.extend(labels.numpy().tolist())

    y_true = np.asarray(all_true, dtype=int)
    y_pred = np.asarray(all_pred, dtype=int)
    accuracy = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    return y_true, y_pred, accuracy


def save_torch_checkpoint(
    model,
    path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a PyTorch model state_dict and metadata dictionary."""
    import torch

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, output_path)
    return output_path


def load_torch_checkpoint(
    model,
    path: Path | str,
    device,
) -> tuple[Any, dict[str, Any]]:
    """Load a saved PyTorch checkpoint into an existing model instance."""
    import torch

    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload.get("metadata", {})
