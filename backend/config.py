"""Centralized configuration for the RadiLens V2 inference engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class EngineConfig:
    """Runtime configuration with CPU-first defaults and bounded XAI budgets."""

    models_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RADILENS_MODELS_DIR", str(PROJECT_ROOT / "models")))
    )
    outputs_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RADILENS_OUTPUTS_DIR", str(PROJECT_ROOT / "outputs")))
    )
    device_preference: str = field(
        default_factory=lambda: os.getenv("RADILENS_DEVICE", "cpu").strip().lower()
    )
    max_image_bytes: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_IMAGE_BYTES", str(25 * 1024 * 1024)))
    )
    max_image_pixels: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_IMAGE_PIXELS", str(40_000_000)))
    )
    cache_models: bool = field(
        default_factory=lambda: _env_bool("RADILENS_CACHE_MODELS", True)
    )
    default_seed: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_DEFAULT_SEED", "42"))
    )
    lime_num_samples: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_LIME_NUM_SAMPLES", "120"))
    )
    shap_max_evals: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_SHAP_MAX_EVALS", "64"))
    )
    shap_batch_size: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_SHAP_BATCH_SIZE", "8"))
    )
    segmentation_threshold: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_SEGMENTATION_THRESHOLD", "0.5"))
    )


def get_default_config() -> EngineConfig:
    """Return a fresh EngineConfig instance reflecting current environment variables."""
    return EngineConfig()
