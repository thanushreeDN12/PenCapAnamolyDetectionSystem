"""Centralized configuration for the PenCap AI defect detection backend."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with defaults."""

    base_dir: Path = field(default_factory=lambda: Path(os.getenv("PENCAP_BASE_DIR", ".")))
    model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("PENCAP_MODEL_PATH", "runs/pen_cap/pen_cap_model/weights/best.pt")
        )
    )
    onnx_model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("PENCAP_ONNX_PATH", "runs/pen_cap/pen_cap_model/weights/best.onnx")
        )
    )
    dataset_dir: Path = field(
        default_factory=lambda: Path(os.getenv("PENCAP_DATASET_DIR", "dataset"))
    )
    logs_dir: Path = field(
        default_factory=lambda: Path(os.getenv("PENCAP_LOGS_DIR", "logs"))
    )

    default_conf_threshold: float = float(os.getenv("PENCAP_CONF_THRESHOLD", "0.25"))
    uncertainty_low: float = float(os.getenv("PENCAP_UNCERTAINTY_LOW", "0.25"))
    uncertainty_high: float = float(os.getenv("PENCAP_UNCERTAINTY_HIGH", "0.65"))
    retrain_min_samples: int = int(os.getenv("PENCAP_RETRAIN_MIN_SAMPLES", "20"))
    target_fps: float = float(os.getenv("PENCAP_TARGET_FPS", "38.0"))
    image_size: int = int(os.getenv("PENCAP_IMAGE_SIZE", "640"))
    prefer_onnx: bool = _env_bool("PENCAP_PREFER_ONNX", True)
    onnx_threads: int = int(os.getenv("PENCAP_ONNX_THREADS", "4"))

    classes: Dict[int, str] = field(
        default_factory=lambda: {0: "UNCAPPED", 1: "CAPPED"}
    )

    @property
    def images_dir(self) -> Path:
        return self.dataset_dir / "images"

    @property
    def labels_dir(self) -> Path:
        return self.dataset_dir / "labels"

    def ensure_dirs(self) -> None:
        for d in (self.images_dir, self.labels_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
