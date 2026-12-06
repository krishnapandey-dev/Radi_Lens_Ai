"""Thread-safe model registry with single-flight loading, strict LRU bounds, and lease protection."""

from __future__ import annotations

import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Event, RLock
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


class CacheCapacityError(RuntimeError):
    """Raised when model cache capacity is exhausted by active execution leases."""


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


@dataclass
class _InFlightLoad:
    """Synchronization primitive for single-flight checkpoint loading."""

    event: Event = field(default_factory=Event)
    entry: LoadedModelEntry | None = None
    actual_key: str | None = None
    error: BaseException | None = None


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
    """Thread-safe model registry with single-flight loading, strict LRU capacity, and active leases.

    Ownership semantics:
    - `acquire_model()` grants a protected execution lease preventing LRU eviction or immediate
      unload while inference or XAI is running. Production inference must use `acquire_model()`.
    - `get_model()` returns a direct cached reference without an active lease (intended for
      single-threaded scripts/tests; cached entries remain subject to subsequent LRU eviction).
    - When `cache_models=False` or `max_cached_models=0`, entries are uncached and owned solely by
      the caller/lease context.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        registrations: dict[str, ModelRegistration] | None = None,
        verify_checksum: bool = True,
    ) -> None:
        self.config = config or get_default_config()
        self._registrations = dict(registrations or DEFAULT_REGISTRATIONS)
        self._verify_checksum = verify_checksum
        self._lock = RLock()
        self._cond = Condition(self._lock)
        self._cache: OrderedDict[str, LoadedModelEntry] = OrderedDict()
        self._metadata_cache: dict[str, CheckpointMetadata] = {}
        self._inflight: dict[str, _InFlightLoad] = {}
        self._active_leases: dict[str, int] = {}
        self._pending_eviction: set[str] = set()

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
        # Release temporary checkpoint state_dict immediately after strict weight copy
        del state_dict
        target_layers = get_xai_target_layers(model_id, model)
        entry = LoadedModelEntry(
            registration=reg,
            metadata=meta,
            model=model,
            device=actual_device,
            target_layers=target_layers,
        )
        return entry, f"{model_id}:{actual_device.type}"

    def _evict_one_idle_lru(self) -> bool:
        """Evict the oldest unleased cache entry. Caller must hold self._lock."""
        for k in list(self._cache.keys()):
            if self._active_leases.get(k, 0) == 0:
                del self._cache[k]
                self._pending_eviction.discard(k)
                return True
        return False

    def _evict_lru_if_needed(self) -> None:
        """Trim idle entries down to max_cached_models. Caller must hold self._lock."""
        max_items = self.config.max_cached_models if self.config.cache_models else 0
        if max_items <= 0:
            for k in list(self._cache.keys()):
                if self._active_leases.get(k, 0) == 0:
                    del self._cache[k]
                    self._pending_eviction.discard(k)
                else:
                    self._pending_eviction.add(k)
            return

        while len(self._cache) > max_items:
            if not self._evict_one_idle_lru():
                break

    def _reserve_slot_or_wait(self, cache_key: str, deadline: float) -> None:
        """Ensure a cache slot is available (evicting idle LRU or waiting boundedly for leases).

        Caller must hold self._cond. Returns immediately if ``cache_key`` becomes cached
        or in-flight while waiting.
        """
        max_items = self.config.max_cached_models
        while (
            cache_key not in self._cache
            and cache_key not in self._inflight
            and (len(self._cache) + len(self._inflight)) >= max_items
        ):
            if self._evict_one_idle_lru():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise CacheCapacityError(
                    f"Model cache capacity ({max_items}) is exhausted by active execution leases."
                )
            self._cond.wait(timeout=remaining)

    def inspect_model(self, model_id: str) -> CheckpointMetadata:
        """Inspect checkpoint metadata without keeping weights in memory."""
        with self._lock:
            if model_id in self._metadata_cache:
                return self._metadata_cache[model_id]
        reg = self.get_registration(model_id)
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
        del arch, state_dict
        with self._lock:
            self._metadata_cache[model_id] = meta
        return meta

    def _acquire_cached_entry(
        self,
        model_id: str,
        device_override: str | None,
        take_lease: bool,
    ) -> tuple[LoadedModelEntry, str]:
        """Single-flight cache lookup/load enforcing max_cached_models and optional lease."""
        reg = self.get_registration(model_id)
        target_device = resolve_device(device_override or self.config.device_preference)
        cache_key = f"{reg.model_id}:{target_device.type}"
        deadline = time.monotonic() + float(self.config.cache_wait_timeout_seconds)

        while True:
            inflight_to_wait: _InFlightLoad | None = None
            my_inflight: _InFlightLoad | None = None

            with self._cond:
                # 1. Cache hit on requested key
                if cache_key in self._cache:
                    entry = self._cache[cache_key]
                    self._pending_eviction.discard(cache_key)
                    self._cache.move_to_end(cache_key)
                    if take_lease:
                        self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1
                    return entry, cache_key

                # 2. Join existing in-flight load for the same key
                if cache_key in self._inflight:
                    inflight_to_wait = self._inflight[cache_key]
                else:
                    # 3. Reserve slot (evict idle LRU or wait boundedly if all leased)
                    self._reserve_slot_or_wait(cache_key, deadline)
                    # Re-check cache/inflight after waking from any condition wait
                    if cache_key in self._cache:
                        entry = self._cache[cache_key]
                        self._pending_eviction.discard(cache_key)
                        self._cache.move_to_end(cache_key)
                        if take_lease:
                            self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1
                        return entry, cache_key
                    if cache_key in self._inflight:
                        inflight_to_wait = self._inflight[cache_key]
                    else:
                        my_inflight = _InFlightLoad()
                        self._inflight[cache_key] = my_inflight

            # Wait outside self._lock on in-flight load started by another thread
            if inflight_to_wait is not None:
                inflight_to_wait.event.wait()
                if inflight_to_wait.error is not None:
                    raise inflight_to_wait.error
                actual_k = inflight_to_wait.actual_key
                if actual_k is not None:
                    with self._cond:
                        if actual_k in self._cache:
                            entry = self._cache[actual_k]
                            self._pending_eviction.discard(actual_k)
                            self._cache.move_to_end(actual_k)
                            if take_lease:
                                self._active_leases[actual_k] = self._active_leases.get(actual_k, 0) + 1
                            return entry, actual_k
                continue

            # Single-flight leader executes the checkpoint load outside self._lock
            assert my_inflight is not None
            try:
                loaded_entry, actual_key = self._load_fresh_entry(
                    model_id,
                    device_override=device_override,
                )
            except BaseException as exc:
                with self._cond:
                    self._inflight.pop(cache_key, None)
                    my_inflight.error = exc
                    my_inflight.event.set()
                    self._cond.notify_all()
                raise

            with self._cond:
                self._inflight.pop(cache_key, None)
                if actual_key in self._cache:
                    # E.g., CPU fallback matched an already-cached CPU key
                    del loaded_entry
                    entry = self._cache[actual_key]
                    self._pending_eviction.discard(actual_key)
                    self._cache.move_to_end(actual_key)
                else:
                    self._cache[actual_key] = loaded_entry
                    self._cache.move_to_end(actual_key)
                    entry = loaded_entry
                self._evict_lru_if_needed()
                if take_lease:
                    self._active_leases[actual_key] = self._active_leases.get(actual_key, 0) + 1
                my_inflight.entry = entry
                my_inflight.actual_key = actual_key
                my_inflight.event.set()
                self._cond.notify_all()
                return entry, actual_key

    def _release_lease(self, actual_key: str) -> None:
        with self._cond:
            remaining = max(0, self._active_leases.get(actual_key, 1) - 1)
            if remaining == 0:
                self._active_leases.pop(actual_key, None)
                if actual_key in self._pending_eviction:
                    self._pending_eviction.discard(actual_key)
                    self._cache.pop(actual_key, None)
            else:
                self._active_leases[actual_key] = remaining
            self._evict_lru_if_needed()
            self._cond.notify_all()

    def get_model(
        self,
        model_id: str,
        device_override: str | None = None,
    ) -> LoadedModelEntry:
        """Return an eval-mode model entry (direct unleased reference when cached).

        For concurrent or production inference, prefer `acquire_model()` so active execution
        is protected from LRU eviction.
        """
        cache_enabled = self.config.cache_models and self.config.max_cached_models > 0
        if not cache_enabled:
            entry, _ = self._load_fresh_entry(model_id, device_override=device_override)
            return entry

        entry, _ = self._acquire_cached_entry(
            model_id=model_id,
            device_override=device_override,
            take_lease=False,
        )
        return entry

    @contextmanager
    def acquire_model(
        self,
        model_id: str,
        device_override: str | None = None,
    ) -> Iterator[LoadedModelEntry]:
        """Acquire a lease-protected model entry (or ephemeral uncached entry when caching is off)."""
        cache_enabled = self.config.cache_models and self.config.max_cached_models > 0
        if not cache_enabled:
            entry, _ = self._load_fresh_entry(model_id, device_override=device_override)
            try:
                yield entry
            finally:
                entry = None  # type: ignore[assignment]
            return

        entry, actual_key = self._acquire_cached_entry(
            model_id=model_id,
            device_override=device_override,
            take_lease=True,
        )
        try:
            yield entry
        finally:
            entry = None  # type: ignore[assignment]
            self._release_lease(actual_key)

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

    def inflight_load_keys(self) -> list[str]:
        """Return cache keys currently undergoing single-flight loading."""
        with self._lock:
            return list(self._inflight.keys())

    def unload_model(self, model_id: str) -> bool:
        """Evict cached instances of model_id immediately if idle, else defer until lease exit."""
        with self._cond:
            keys = [k for k in self._cache if k.startswith(f"{model_id}:")]
            immediate = True
            for k in keys:
                if self._active_leases.get(k, 0) > 0:
                    self._pending_eviction.add(k)
                    immediate = False
                else:
                    self._pending_eviction.discard(k)
                    del self._cache[k]
            self._cond.notify_all()
            return immediate

    def clear_cache(self) -> None:
        """Release all idle cached model weights; active models are deferred until lease exit."""
        with self._cond:
            for k in list(self._cache.keys()):
                if self._active_leases.get(k, 0) > 0:
                    self._pending_eviction.add(k)
                else:
                    self._pending_eviction.discard(k)
                    del self._cache[k]
            self._cond.notify_all()
