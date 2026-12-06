"""Centralized configuration and server-enforced resource limits for RadiLens V2."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class EngineConfig:
    """Validated runtime configuration with CPU-baseline defaults and hard safety ceilings.

    Conservative defaults are calibrated from Phase 1 Apple M1 (8 GB RAM) CPU benchmarks:
    - Quick mode: ~1.48 s
    - Comparative mode (4 models + PSPNet): ~5.48 s, peak RSS ~2.34 GB
    - LIME/SHAP perturbation workloads are bounded to avoid CPU exhaustion.
    """

    models_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RADILENS_MODELS_DIR", str(PROJECT_ROOT / "models")))
    )
    outputs_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RADILENS_OUTPUTS_DIR", str(PROJECT_ROOT / "outputs")))
    )
    device_preference: str = field(
        default_factory=lambda: os.getenv("RADILENS_DEVICE", "cpu").strip().lower()
    )

    # Image decoding safety ceilings
    max_image_bytes: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_IMAGE_BYTES", str(25 * 1024 * 1024)))
    )
    max_image_width: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_IMAGE_WIDTH", "8192"))
    )
    max_image_height: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_IMAGE_HEIGHT", "8192"))
    )
    max_image_pixels: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_IMAGE_PIXELS", str(40_000_000)))
    )

    # Model caching & memory controls
    cache_models: bool = field(
        default_factory=lambda: _env_bool("RADILENS_CACHE_MODELS", True)
    )
    max_cached_models: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_CACHED_MODELS", "4"))
    )
    cache_wait_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_CACHE_WAIT_TIMEOUT_SECONDS", "30.0"))
    )
    xai_serialized_execution: bool = field(
        default_factory=lambda: _env_bool("RADILENS_XAI_SERIALIZED", True)
    )

    # Deterministic seed
    default_seed: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_DEFAULT_SEED", "42"))
    )

    # Server-controlled XAI workload limits (request values cannot exceed these ceilings)
    min_lime_samples: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MIN_LIME_SAMPLES", "10"))
    )
    max_lime_samples: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_LIME_SAMPLES", "300"))
    )
    lime_num_samples: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_LIME_NUM_SAMPLES", "120"))
    )
    max_lime_batch_size: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_LIME_BATCH_SIZE", "32"))
    )
    lime_batch_size: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_LIME_BATCH_SIZE", "16"))
    )

    min_shap_evals: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MIN_SHAP_EVALS", "8"))
    )
    max_shap_evals: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_SHAP_EVALS", "128"))
    )
    shap_max_evals: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_SHAP_MAX_EVALS", "64"))
    )
    max_shap_batch_size: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_SHAP_BATCH_SIZE", "16"))
    )
    shap_batch_size: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_SHAP_BATCH_SIZE", "8"))
    )

    max_selected_models: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_SELECTED_MODELS", "4"))
    )
    max_explanation_combinations: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_XAI_COMBINATIONS", "4"))
    )
    # Estimated abstract workload units (not an enforced wall-clock execution timeout)
    max_estimated_xai_workload_units: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_XAI_WORKLOAD_UNITS", "1200"))
    )
    max_xai_visualization_edge: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_XAI_VIZ_EDGE", "1024"))
    )

    # Segmentation probability threshold and provisional quality gating thresholds
    segmentation_threshold: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_SEGMENTATION_THRESHOLD", "0.5"))
    )
    min_combined_lung_coverage: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_MIN_LUNG_COVERAGE", "0.05"))
    )
    max_combined_lung_coverage: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_MAX_LUNG_COVERAGE", "0.85"))
    )
    min_single_lung_coverage: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_MIN_SINGLE_LUNG_COVERAGE", "0.01"))
    )
    max_lung_overlap_ratio: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_MAX_LUNG_OVERLAP", "0.20"))
    )
    segmentation_fallback_policy: Literal["fail", "fallback_to_original"] = field(
        default_factory=lambda: os.getenv("RADILENS_SEG_FALLBACK_POLICY", "fail").strip().lower()  # type: ignore[arg-type]
    )

    # Server-controlled suitability policy & pretrained verifier (never overrideable by untrusted requests)
    allow_uncertain_inputs: bool = field(
        default_factory=lambda: _env_bool("RADILENS_ALLOW_UNCERTAIN_INPUTS", False)
    )
    enable_pretrained_content_verifier: bool = field(
        default_factory=lambda: _env_bool("RADILENS_ENABLE_CONTENT_VERIFIER", True)
    )
    verifier_allow_weight_download: bool = field(
        default_factory=lambda: _env_bool("RADILENS_VERIFIER_ALLOW_DOWNLOAD", False)
    )
    verifier_weights_path: Path | None = field(
        default_factory=lambda: (
            Path(os.environ["RADILENS_VERIFIER_WEIGHTS_PATH"])
            if os.getenv("RADILENS_VERIFIER_WEIGHTS_PATH")
            else None
        )
    )
    verifier_lateral_rejection_threshold: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_VERIFIER_LATERAL_REJECT_THRESHOLD", "0.90"))
    )
    verifier_frontal_acceptance_threshold: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_VERIFIER_FRONTAL_ACCEPT_THRESHOLD", "0.95"))
    )
    verifier_allow_auto_accept: bool = field(
        default_factory=lambda: _env_bool("RADILENS_VERIFIER_ALLOW_AUTO_ACCEPT", False)
    )
    allow_preprocessing_override: bool = field(
        default_factory=lambda: _env_bool("RADILENS_ALLOW_PREPROCESSING_OVERRIDE", False)
    )

    def __post_init__(self) -> None:
        if self.device_preference not in {"cpu", "mps", "cuda", "auto"}:
            raise ValueError(f"Unsupported device_preference: {self.device_preference}")
        if self.max_image_bytes <= 0:
            raise ValueError("max_image_bytes must be positive.")
        if self.max_image_width <= 0 or self.max_image_height <= 0:
            raise ValueError("max_image_width and max_image_height must be positive.")
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels must be positive.")
        if self.max_cached_models < 0:
            raise ValueError("max_cached_models cannot be negative.")
        if self.cache_wait_timeout_seconds < 0.0:
            raise ValueError("cache_wait_timeout_seconds cannot be negative.")
        if self.min_lime_samples <= 0 or self.min_lime_samples > self.max_lime_samples:
            raise ValueError("Invalid LIME sample bounds: require 0 < min_lime_samples <= max_lime_samples.")
        if not (self.min_lime_samples <= self.lime_num_samples <= self.max_lime_samples):
            raise ValueError("lime_num_samples must fall within [min_lime_samples, max_lime_samples].")
        if self.lime_batch_size <= 0 or self.lime_batch_size > self.max_lime_batch_size:
            raise ValueError("lime_batch_size must be in [1, max_lime_batch_size].")
        if self.min_shap_evals <= 0 or self.min_shap_evals > self.max_shap_evals:
            raise ValueError("Invalid SHAP eval bounds: require 0 < min_shap_evals <= max_shap_evals.")
        if not (self.min_shap_evals <= self.shap_max_evals <= self.max_shap_evals):
            raise ValueError("shap_max_evals must fall within [min_shap_evals, max_shap_evals].")
        if self.shap_batch_size <= 0 or self.shap_batch_size > self.max_shap_batch_size:
            raise ValueError("shap_batch_size must be in [1, max_shap_batch_size].")
        if not (1 <= self.max_selected_models <= 4):
            raise ValueError("max_selected_models must be between 1 and 4.")
        if not (0 <= self.max_explanation_combinations <= 16):
            raise ValueError("max_explanation_combinations must be between 0 and 16.")
        if self.max_estimated_xai_workload_units < 0:
            raise ValueError("max_estimated_xai_workload_units cannot be negative.")
        if self.max_xai_visualization_edge <= 0:
            raise ValueError("max_xai_visualization_edge must be positive.")
        if not (0.0 < self.segmentation_threshold < 1.0):
            raise ValueError("segmentation_threshold must be strictly between 0 and 1.")
        if not (0.0 <= self.min_combined_lung_coverage < self.max_combined_lung_coverage <= 1.0):
            raise ValueError("Invalid lung coverage bounds.")
        if not (0.0 <= self.min_single_lung_coverage <= 1.0):
            raise ValueError("min_single_lung_coverage must be in [0, 1].")
        if not (0.0 <= self.max_lung_overlap_ratio <= 1.0):
            raise ValueError("max_lung_overlap_ratio must be in [0, 1].")
        if self.segmentation_fallback_policy not in {"fail", "fallback_to_original"}:
            raise ValueError(
                f"Invalid segmentation_fallback_policy: {self.segmentation_fallback_policy}"
            )
        if not (0.5 < self.verifier_lateral_rejection_threshold <= 1.0):
            raise ValueError("verifier_lateral_rejection_threshold must be in (0.5, 1.0].")
        if not (0.5 < self.verifier_frontal_acceptance_threshold <= 1.0):
            raise ValueError("verifier_frontal_acceptance_threshold must be in (0.5, 1.0].")


def get_default_config() -> EngineConfig:
    """Return a validated EngineConfig instance from current environment variables."""
    return EngineConfig()
