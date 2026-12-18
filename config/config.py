"""Central configuration for the Explainable AI (XAI) portfolio project."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
RESULTS_DIR: Path = REPORTS_DIR / "results"

SHAP_FIGURES_DIR: Path = FIGURES_DIR / "shap"
LIME_FIGURES_DIR: Path = FIGURES_DIR / "lime"
PDP_FIGURES_DIR: Path = FIGURES_DIR / "pdp"
GRADCAM_FIGURES_DIR: Path = FIGURES_DIR / "gradcam"

DEFAULT_RANDOM_SEED: int = 42
DEFAULT_TEST_SIZE: float = 0.2


@dataclass
class SHAPConfig:
    """Configuration for the SHAP Breast Cancer classification experiment."""

    random_state: int = DEFAULT_RANDOM_SEED
    test_size: float = DEFAULT_TEST_SIZE
    n_estimators: int = 100
    max_depth: int | None = None
    explained_class_index: int = 1  # 0 = malignant, 1 = benign
    sample_index: int = 0
    max_display: int = 12


@dataclass
class LIMEConfig:
    """Configuration for the LIME Titanic survival experiment."""

    random_state: int = DEFAULT_RANDOM_SEED
    test_size: float = DEFAULT_TEST_SIZE
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3
    features: Tuple[str, ...] = (
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked",
    )
    categorical_features: Tuple[str, ...] = ("pclass", "sex", "embarked")
    target: str = "survived"
    class_names: Tuple[str, str] = ("Did Not Survive", "Survived")
    num_features: int = 7
    num_samples: int = 2000


@dataclass
class PDPConfig:
    """Configuration for the PDP & ICE California Housing regression experiment."""

    random_state: int = DEFAULT_RANDOM_SEED
    test_size: float = DEFAULT_TEST_SIZE
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3
    grid_resolution: int = 50
    grid_resolution_2d: int = 25
    ice_samples: int = 200
    ice_subsample: int = 80
    multi_features: Tuple[str, ...] = ("MedInc", "HouseAge", "AveRooms", "AveOccup")
    interaction_pair: Tuple[str, str] = ("MedInc", "HouseAge")


@dataclass
class GradCAMConfig:
    """Configuration for the Grad-CAM CIFAR-10 image classification experiment."""

    random_state: int = DEFAULT_RANDOM_SEED
    batch_size: int = 64
    epochs: int = 10
    quick_epochs: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_train_samples: int | None = None
    quick_train_samples: int = 10000
    max_test_eval_samples: int | None = None
    num_workers: int = 0
    cifar10_mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    cifar10_std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)
    class_names: Tuple[str, ...] = (
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    )
    model_filename: str = "cifar10_cnn.pt"
    sample_indices: Tuple[int, ...] = field(default_factory=lambda: (0, 1, 2, 3))
