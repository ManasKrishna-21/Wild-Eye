"""Central configuration for WildEye.

Every path, hyperparameter and threshold used anywhere in src/wildeye/ or
app.py is defined here, once, and imported everywhere else. Nothing outside
this file should hardcode an image size, a learning rate, a confidence
threshold or a path -- that discipline is what lets a reviewer (or you, in
six months) change one number in one place and trust the whole pipeline
picks it up.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR: Path = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Paths:
    """Every filesystem location the project touches."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    dataset_split_dir: Path = BASE_DIR / "data" / "dataset_split"
    models_dir: Path = BASE_DIR / "models"
    experiments_dir: Path = BASE_DIR / "experiments"
    logs_dir: Path = BASE_DIR / "logs"
    test_clips_dir: Path = BASE_DIR / "test_clips"
    webcam_captures_dir: Path = BASE_DIR / "webcam_captures"
    static_dir: Path = BASE_DIR / "static"
    gradcam_samples_dir: Path = BASE_DIR / "static" / "gradcam_samples"

    mobilenetv2_model: Path = BASE_DIR / "models" / "mobilenetv2_best.keras"
    efficientnetb0_model: Path = BASE_DIR / "models" / "efficientnetb0_best.keras"
    shipped_model: Path = BASE_DIR / "models" / "species_classifier.keras"
    shipped_tflite: Path = BASE_DIR / "models" / "species_classifier.tflite"
    class_names_json: Path = BASE_DIR / "models" / "class_names.json"

    results_json: Path = BASE_DIR / "experiments" / "results.json"
    detection_log_csv: Path = BASE_DIR / "logs" / "detection_log.csv"
    dataset_card_md: Path = BASE_DIR / "data" / "DATASET_CARD.md"
    model_card_md: Path = BASE_DIR / "MODEL_CARD.md"

    def ensure_all(self) -> None:
        """Create every directory this config references, if missing."""
        for attr_name in (
            "data_dir",
            "dataset_split_dir",
            "models_dir",
            "experiments_dir",
            "logs_dir",
            "test_clips_dir",
            "webcam_captures_dir",
            "static_dir",
            "gradcam_samples_dir",
        ):
            Path(getattr(self, attr_name)).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    """Dataset, split and augmentation parameters."""

    kaggle_dataset_slug: str = "iamsouravbanerjee/animal-image-dataset-90-different-animals"
    img_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Augmentation magnitudes, applied only at training time.
    rotation_factor: float = 0.15
    zoom_factor: float = 0.10
    brightness_factor: float = 0.20
    contrast_factor: float = 0.20


@dataclass(frozen=True)
class TrainConfig:
    """Two-stage transfer-learning hyperparameters, shared by every architecture."""

    stage1_learning_rate: float = 1e-3
    stage2_learning_rate: float = 1e-4
    stage1_epochs: int = 20
    stage2_epochs: int = 15
    fine_tune_at_layer: int = 100
    dropout_rate: float = 0.3
    early_stopping_patience: int = 5
    use_focal_loss: bool = False


@dataclass(frozen=True)
class DeploymentConfig:
    """Edge-export and benchmarking parameters."""

    representative_dataset_size: int = 100
    latency_benchmark_runs: int = 100
    latency_warmup_runs: int = 10


@dataclass(frozen=True)
class DetectionConfig:
    """Motion detection and live-pipeline thresholds."""

    motion_min_area: int = 500
    confidence_threshold: float = 0.6
    log_every_n_frames: int = 15
    mog2_history: int = 500
    mog2_var_threshold: float = 50.0
    live_capture_interval_ms: int = 800
    live_session_ttl_seconds: int = 120
    alert_species: list[str] = field(default_factory=lambda: ["dog"])


@dataclass(frozen=True)
class AppConfig:
    """Flask runtime settings."""

    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = True


@dataclass(frozen=True)
class WildEyeConfig:
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    app: AppConfig = field(default_factory=AppConfig)


# Single shared instance -- import this, never instantiate your own.
CONFIG = WildEyeConfig()

# Optional: pull a Kaggle token from the environment rather than hardcoding
# it anywhere. Set KAGGLE_USERNAME / KAGGLE_KEY, or point KAGGLE_CONFIG_DIR
# at a directory containing kaggle.json, before running data prep.
KAGGLE_USERNAME: str | None = os.environ.get("KAGGLE_USERNAME")
KAGGLE_KEY: str | None = os.environ.get("KAGGLE_KEY")
