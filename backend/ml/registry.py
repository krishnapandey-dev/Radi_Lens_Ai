"""Centralized model registry with LRU bounds, lease protection, and serialized execution locks."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Callable, Iterator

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
    """Runtime model bundle with its own execution lock for hook/gradient safety."""

    registration: ModelRegistration
    metadata: CheckpointMetadata
    model: nn.Module
    device: torch.device
    target_layers: list[nn.Module] = field(default_factory=list)
    exec_lock: RLock = field(default_factory=RLock)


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
    """Thread-safe model registry with single-instance caching, LRU eviction, and lease protection."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        registrations: dict[str, ModelRegistration] | None = None,
        verify_checksum: bool = True,
    ) -> None:
        self.config = config or get_default_config()
        self._registrations = dict(registrations or DEFAULT_REGISTRATIONS)
        self._verify_checksum = verify_checksum
        self._cache: OrderedDict[str, LoadedModelEntry] = OrderedDict()
        self._metadata_cache: dict[str, CheckpointMetadata] = {}
        self._active_leases: dict[str, int] = {}
        self._pending_eviction: set[str] = set()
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

    def _load_fresh_entry(
        self,
        model_id: str,
        device_override: str | None = None,
    ) -> tuple[LoadedModelEntry, str]:
        reg = self.get_registration(model_id)
        target_device = resolve_device(device_override or self.config.device_preference)
        ckpt_path = self.get_checkpoint_path(model_id)
        expected = reg.expected_sha256 if self._verify_checksum else None
        arch = self._build_architecture(reg)
        meta, state_dict = inspect_checkpoint(
            model_id=model_id,
            path=ckpt_path,
            default_threshold=reg.default_threshold,
            expected_sha256=expected,
            instantiated_model=arch,
        )
        with self._lock:
            self._metadata_cache[model_id] = meta

        model, actual_device = load_strict_model(arch, state_dict, target_device)
        target_layers = get_xai_target_layers(model_id, model)
        entry = LoadedModelEntry(
            registration=reg,
            metadata=meta,
            model=model,
            device=actual_device,
            target_layers=target_layers,
        )
        return entry, f"{model_id}:{actual_device.type}"

    def _evict_lru_if_needed(self) -> None:
        max_items = self.config.max_cached_models
        if max_items <= 0:
            # Cannot cache anything; drop unleased items
            for k in list(self._cache.keys()):
                if self._active_leases.get(k, 0) == 0:
                    del self._cache[k]
                else:
                    self._pending_eviction.add(k)
            return

        while len(self._cache) > max_items:
            evicted = False
            for k in list(self._cache.keys()):
                if self._active_leases.get(k, 0) == 0:
                    del self._cache[k]
                    self._pending_eviction.discard(k)
                    evicted = True
                    break
            if not evicted:
                break

    def inspect_model(self, model_id: str) -> CheckpointMetadata:
        """Inspect checkpoint metadata without keeping weights in memory."""
        with self._lock:
            if model_id in self._metadata_cache:
                return self._metadata_cache[model_id]
        reg = self.get_registration(model_id)
        ckpt_path = self.get_checkpoint_path(model_id)
        expected = reg.expected_sha256 if self._verify_checksum else None
        arch = self._build_architecture(reg)
        meta, _ = inspect_checkpoint(
            model_id=model_id,
            path=ckpt_path,
            default_threshold=reg.default_threshold,
            expected_sha256=expected,
            instantiated_model=arch,
        )
        with self._lock:
            self._metadata_cache[model_id] = meta
        return meta

    def get_model(
        self,
        model_id: str,
        device_override: str | None = None,
    ) -> LoadedModelEntry:
        """Return a cached eval-mode model entry, enforcing LRU max_cached_models."""
        reg = self.get_registration(model_id)
        target_device = resolve_device(device_override or self.config.device_preference)
        cache_key = f"{reg.model_id}:{target_device.type}"

        with self._lock:
            if self.config.cache_models and self.config.max_cached_models > 0 and cache_key in self._cache:
                self._pending_eviction.discard(cache_key)
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

        entry, actual_key = self._load_fresh_entry(model_id, device_override=device_override)
        with self._lock:
            if self.config.cache_models and self.config.max_cached_models > 0:
                if actual_key in self._cache:
                    self._cache.move_to_end(actual_key)
                    return self._cache[actual_key]
                self._cache[actual_key] = entry
                self._cache.move_to_end(actual_key)
                self._evict_lru_if_needed()
            return entry

    @contextmanager
    def acquire_model(
        self,
        model_id: str,
        device_override: str | None = None,
    ) -> Iterator[LoadedModelEntry]:
        """Lease a model safely so eviction cannot drop it mid-inference or mid-XAI.

        When caching is disabled (`cache_models=False` or `max_cached_models=0`), the model
        is loaded for the duration of the context and released upon exit.
        """
        cache_enabled = self.config.cache_models and self.config.max_cached_models > 0
        if not cache_enabled:
            entry, _ = self._load_fresh_entry(model_id, device_override=device_override)
            try:
                yield entry
            finally:
                del entry
            return

        reg = self.get_registration(model_id)
        target_device = resolve_device(device_override or self.config.device_preference)
        cache_key = f"{reg.model_id}:{target_device.type}"

        with self._lock:
            if cache_key in self._cache:
                entry = self._cache[cache_key]
                self._pending_eviction.discard(cache_key)
                self._cache.move_to_end(cache_key)
                actual_key = cache_key
                self._active_leases[actual_key] = self._active_leases.get(actual_key, 0) + 1
            else:
                entry = None
                actual_key = cache_key

        if entry is None:
            loaded_entry, actual_key = self._load_fresh_entry(model_id, device_override=device_override)
            with self._lock:
                if actual_key in self._cache:
                    entry = self._cache[actual_key]
                    self._cache.move_to_end(actual_key)
                else:
                    self._cache[actual_key] = loaded_entry
                    self._cache.move_to_end(actual_key)
                    entry = loaded_entry
                self._active_leases[actual_key] = self._active_leases.get(actual_key, 0) + 1
                self._evict_lru_if_needed()

        try:
            yield entry
        finally:
            with self._lock:
                remaining = max(0, self._active_leases.get(actual_key, 1) - 1)
                if remaining == 0:
                    self._active_leases.pop(actual_key, None)
                    if actual_key in self._pending_eviction:
                        self._pending_eviction.discard(actual_key)
                        self._cache.pop(actual_key, None)
                else:
                    self._active_leases[actual_key] = remaining

    def is_loaded(self, model_id: str) -> bool:
        """Check whether any device instance of model_id is currently cached."""
        with self._lock:
            return any(k.startswith(f"{model_id}:") for k in self._cache)

    def cached_model_ids(self) -> list[str]:
        """Return currently cached cache keys in LRU order (oldest first)."""
        with self._lock:
            return list(self._cache.keys())

    def active_lease_count(self, model_id: str) -> int:
        """Return active execution lease count for model_id."""
        with self._lock:
            return sum(v for k, v in self._active_leases.items() if k.startswith(f"{model_id}:"))

    def unload_model(self, model_id: str) -> bool:
        """Evict cached instances of model_id immediately if idle, else defer until lease exit."""
        with self._lock:
            keys = [k for k in self._cache if k.startswith(f"{model_id}:")]
            immediate = True
            for k in keys:
                if self._active_leases.get(k, 0) > 0:
                    self._pending_eviction.add(k)
                    immediate = False
                else:
                    self._pending_eviction.discard(k)
                    del self._cache[k]
            return immediate

    def clear_cache(self) -> None:
        """Release all idle cached model weights; active models are deferred until lease exit."""
        with self._lock:
            for k in list(self._cache.keys()):
                if self._active_leases.get(k, 0) > 0:
                    self._pending_eviction.add(k)
                else:
                    self._pending_eviction.discard(k)
                    del self._cache[k]
