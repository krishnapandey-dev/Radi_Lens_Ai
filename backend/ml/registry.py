"""Centralized model registry with lazy single-instance caching and verified metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Callable

import torch
import torch.nn as nn

from backend.config import EngineConfig, get_default_config
from backend.ml.architectures import (
    ARCHITECTURE_BUILDERS,
    get_xai_target_layers,
    resolve_device,
)
from backend.ml.checkpoint_loader import inspect_checkpoint, load_strict_model
from backend.schemas import CheckpointMetadata, PreprocessingSpec


@dataclass(frozen=True)
class ModelRegistration:
    """Static definition of a supported RadiLens V2 classifier."""

    model_id: str
    display_name: str
    checkpoint_filename: str
    expected_sha256: str
    default_threshold: float
    model_version: str
    preprocessing: PreprocessingSpec
    timm_model_name: str | None = None


@dataclass
class LoadedModelEntry:
    """Runtime cached model bundle."""

    registration: ModelRegistration
    metadata: CheckpointMetadata
    model: nn.Module
    device: torch.device
    target_layers: list[nn.Module] = field(default_factory=list)


DEFAULT_REGISTRATIONS: dict[str, ModelRegistration] = {
    "resnet18": ModelRegistration(
        model_id="resnet18",
        display_name="ResNet18",
        checkpoint_filename="resnet18_pneumonia_full_dataset.pth",
        expected_sha256="1b219c5edff84478f63c49563b8bd83b181d510c770aa5c1ba005c6f3bd2b94a",
        default_threshold=0.50,
        model_version="resnet18_pneumonia_full_dataset_ep4",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "Checkpoint confirms image_size=224. Resize and ImageNet normalization are "
                "provisional pending verification of original training transforms."
            ),
        ),
    ),
    "densenet121": ModelRegistration(
        model_id="densenet121",
        display_name="DenseNet121",
        checkpoint_filename="densenet121_pneumonia_full_dataset.pth",
        expected_sha256="a878b90ea93b6d413655798bd94b6b43e5bbee3cc99eef6fe04602560239d3c9",
        default_threshold=0.40,
        model_version="densenet121_pneumonia_full_dataset_ep5",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "Checkpoint confirms image_size=224 and threshold=0.40. Resize and ImageNet "
                "normalization are provisional pending verification of original training transforms."
            ),
        ),
    ),
    "vgg16": ModelRegistration(
        model_id="vgg16",
        display_name="VGG16",
        checkpoint_filename="vgg16_pneumonia_full_dataset.pth",
        expected_sha256="7872ed4b35adf718ce7d6c8e8322af9a3cc4594103762823f37532944e90bf57",
        default_threshold=0.50,
        model_version="vgg16_pneumonia_full_dataset_ep4",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "VGG16 classifier.0 expects 25088 features (512x7x7 -> 224x224 input). "
                "Threshold=0.50 and normalization are provisional."
            ),
        ),
    ),
    "davit_tiny": ModelRegistration(
        model_id="davit_tiny",
        display_name="DaViT-Tiny",
        checkpoint_filename="davit_tiny_pneumonia_full_dataset.pth",
        expected_sha256="2b5dd547e7987d3f3377f4414858ce80fe062c6a5c468b551310d2661d31851c",
        default_threshold=0.50,
        model_version="davit_tiny_pneumonia_full_dataset_ep4",
        timm_model_name="davit_tiny.msft_in1k",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "Checkpoint confirms model_name=davit_tiny.msft_in1k, image_size=224, threshold=0.50. "
                "Resize and ImageNet normalization are provisional."
            ),
        ),
    ),
}


class ModelRegistry:
    """Lazy-loading registry that caches at most one loaded instance per (model_id, device)."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        registrations: dict[str, ModelRegistration] | None = None,
        verify_checksum: bool = True,
    ) -> None:
        self.config = config or get_default_config()
        self._registrations = dict(registrations or DEFAULT_REGISTRATIONS)
        self._verify_checksum = verify_checksum
        self._cache: dict[str, LoadedModelEntry] = {}
        self._metadata_cache: dict[str, CheckpointMetadata] = {}
        self._lock = RLock()

    @property
    def supported_models(self) -> list[str]:
        """Return ordered list of registered model identifiers."""
        return list(self._registrations.keys())

    def get_registration(self, model_id: str) -> ModelRegistration:
        """Return registration config or raise KeyError for unknown model_id."""
        if model_id not in self._registrations:
            raise KeyError(
                f"Unknown model_id '{model_id}'. Supported: {self.supported_models}"
            )
        return self._registrations[model_id]

    def get_checkpoint_path(self, model_id: str) -> Path:
        """Resolve full path to the checkpoint file for model_id."""
        reg = self.get_registration(model_id)
        return self.config.models_dir / reg.checkpoint_filename

    def _build_architecture(self, reg: ModelRegistration) -> nn.Module:
        builder: Callable[..., nn.Module] = ARCHITECTURE_BUILDERS[reg.model_id]
        if reg.model_id == "davit_tiny" and reg.timm_model_name:
            return builder(num_classes=2, timm_model_name=reg.timm_model_name)
        return builder(num_classes=2)

    def inspect_model(self, model_id: str) -> CheckpointMetadata:
        """Inspect checkpoint metadata without keeping weights in memory."""
        with self._lock:
            if model_id in self._metadata_cache:
                return self._metadata_cache[model_id]
            reg = self.get_registration(model_id)
            ckpt_path = self.get_checkpoint_path(model_id)
            expected = reg.expected_sha256 if self._verify_checksum else None
            meta, _ = inspect_checkpoint(
                model_id=model_id,
                path=ckpt_path,
                default_threshold=reg.default_threshold,
                expected_sha256=expected,
            )
            self._metadata_cache[model_id] = meta
            return meta

    def get_model(
        self,
        model_id: str,
        device_override: str | None = None,
    ) -> LoadedModelEntry:
        """Return a cached eval-mode model entry, loading lazily on first access."""
        reg = self.get_registration(model_id)
        target_device = resolve_device(device_override or self.config.device_preference)
        cache_key = f"{model_id}:{target_device.type}"

        with self._lock:
            if self.config.cache_models and cache_key in self._cache:
                return self._cache[cache_key]

            ckpt_path = self.get_checkpoint_path(model_id)
            expected = reg.expected_sha256 if self._verify_checksum else None
            meta, state_dict = inspect_checkpoint(
                model_id=model_id,
                path=ckpt_path,
                default_threshold=reg.default_threshold,
                expected_sha256=expected,
            )
            self._metadata_cache[model_id] = meta

            arch = self._build_architecture(reg)
            model, actual_device = load_strict_model(arch, state_dict, target_device)
            target_layers = get_xai_target_layers(model_id, model)

            entry = LoadedModelEntry(
                registration=reg,
                metadata=meta,
                model=model,
                device=actual_device,
                target_layers=target_layers,
            )
            if self.config.cache_models:
                actual_key = f"{model_id}:{actual_device.type}"
                self._cache[actual_key] = entry
            return entry

    def is_loaded(self, model_id: str) -> bool:
        """Check whether any device instance of model_id is currently cached."""
        return any(k.startswith(f"{model_id}:") for k in self._cache)

    def unload_model(self, model_id: str) -> None:
        """Release cached instances of model_id to free memory."""
        with self._lock:
            keys = [k for k in self._cache if k.startswith(f"{model_id}:")]
            for k in keys:
                del self._cache[k]

    def clear_cache(self) -> None:
        """Release all cached model weights."""
        with self._lock:
            self._cache.clear()
