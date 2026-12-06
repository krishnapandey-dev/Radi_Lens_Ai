"""Backlog Phase 1.1.A regression tests for INF-002 (reference release) and INF-003 (concurrent cache)."""

from __future__ import annotations

import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image

from backend.config import EngineConfig
from backend.ml.classification import predict_single
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import (
    DEFAULT_REGISTRATIONS,
    CacheCapacityError,
    LoadedModelEntry,
    ModelRegistry,
)
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    CheckpointMetadata,
    ModelId,
    XAITechnique,
)


class _TinyConvClassifier(nn.Module):
    """Minimal differentiable CNN compatible with Grad-CAM, LIME, and SHAP for unit tests."""

    def __init__(self, bias_pneumonia: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(4, 2)
        with torch.no_grad():
            nn.init.constant_(self.conv1.weight, 0.05)
            nn.init.zeros_(self.conv1.bias)
            nn.init.constant_(self.fc.weight, 0.1)
            self.fc.bias.copy_(torch.tensor([0.0, bias_pneumonia]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _make_tiny_entry(model_id: str, device_str: str = "cpu") -> tuple[LoadedModelEntry, str]:
    reg = DEFAULT_REGISTRATIONS[model_id]
    model = _TinyConvClassifier().eval()
    param_count = sum(p.numel() for p in model.parameters())
    meta = CheckpointMetadata(
        model_id=model_id,
        checkpoint_path=f"models/{reg.checkpoint_filename}",
        file_size_bytes=1024,
        sha256=reg.expected_sha256,
        weights_only_loaded=True,
        state_dict_format="unit_test_dummy",
        architecture_label=reg.display_name,
        timm_model_name=reg.timm_model_name,
        class_names=["NORMAL", "PNEUMONIA"],
        class_to_index={"NORMAL": 0, "PNEUMONIA": 1},
        input_size=224,
        threshold=reg.default_threshold,
        threshold_source="provisional_default",
        weight_dtypes=["float32"],
        parameter_count=param_count,
        trainable_parameter_count=param_count,
        registered_buffer_elements=0,
        state_dict_tensor_elements=param_count,
        tensor_count=4,
        all_tensors_finite=True,
    )
    dev = torch.device(device_str)
    entry = LoadedModelEntry(
        registration=reg,
        metadata=meta,
        model=model,
        device=dev,
        target_layers=[model.conv1],
    )
    return entry, f"{model_id}:{dev.type}"


def _install_instrumented_loader(
    reg: ModelRegistry,
    *,
    fail_on_model_id: str | None = None,
    delay_seconds: float = 0.0,
) -> tuple[list[tuple[str, list[tuple[str, bool, bool]]]], list[tuple[str, weakref.ref, weakref.ref]]]:
    """Instrument ModelRegistry._load_fresh_entry to snapshot prior model weakrefs before loading."""
    transitions: list[tuple[str, list[tuple[str, bool, bool]]]] = []
    created_refs: list[tuple[str, weakref.ref, weakref.ref]] = []

    def _fake_load(model_id: str, device_override: str | None = None) -> tuple[LoadedModelEntry, str]:
        gc.collect()
        alive_snapshot = [
            (prev_id, entry_ref() is not None, model_ref() is not None)
            for prev_id, entry_ref, model_ref in created_refs
        ]
        transitions.append((model_id, alive_snapshot))
        if delay_seconds > 0.0:
            time.sleep(delay_seconds)
        if fail_on_model_id == model_id:
            raise RuntimeError(f"Simulated load failure for {model_id}")
        target_dev = device_override or reg.config.device_preference
        entry, key = _make_tiny_entry(model_id, "cpu" if target_dev == "auto" else target_dev)
        created_refs.append((model_id, weakref.ref(entry), weakref.ref(entry.model)))
        return entry, key

    reg._load_fresh_entry = _fake_load  # type: ignore[method-assign]
    return transitions, created_refs


# ---------------------------------------------------------------------------
# INF-002: Object-lifetime & reference-release tests
# ---------------------------------------------------------------------------


def test_inf002_uncached_previous_model_released_before_next_load_success_and_xai(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
) -> None:
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=False,
        max_cached_models=0,
        max_explanation_combinations=8,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=cfg)
    transitions, created_refs = _install_instrumented_loader(reg)
    pipeline = RadiLensPipeline(config=cfg, registry=reg)

    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=[ModelId.RESNET18, ModelId.DENSENET121, ModelId.VGG16, ModelId.DAVIT_TINY],
            explanations=[XAITechnique.GRADCAM, XAITechnique.LIME],
            run_segmentation=False,
            save_artifacts=False,
            lime_num_samples=15,
        ),
    trusted_reviewed_input=True,
    )

    assert resp.status == "success"
    assert len(transitions) == 4
    # Before loading model N (N > 1), every earlier entry and nn.Module must already be collected.
    for loaded_model, prior_alive in transitions:
        for prev_id, entry_alive, model_alive in prior_alive:
            assert entry_alive is False, (
                f"LoadedModelEntry for {prev_id} stayed alive before loading {loaded_model}"
            )
            assert model_alive is False, (
                f"nn.Module for {prev_id} stayed alive before loading {loaded_model}"
            )

    gc.collect()
    for mid, entry_ref, model_ref in created_refs:
        assert entry_ref() is None, f"LoadedModelEntry leaked after analyze for {mid}"
        assert model_ref() is None, f"nn.Module leaked after analyze for {mid}"
    assert reg.cached_model_ids() == []


def test_inf002_uncached_model_released_before_next_load_after_classification_and_xai_failures(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=False,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=cfg)
    transitions, created_refs = _install_instrumented_loader(reg)
    pipeline = RadiLensPipeline(config=cfg, registry=reg)

    import backend.ml.pipeline as pipeline_mod

    orig_predict = pipeline_mod.predict_single
    orig_gradcam = pipeline_mod.explain_gradcam

    def _failing_predict(**kwargs):
        if kwargs["entry"].registration.model_id == "resnet18":
            raise RuntimeError("Simulated classification crash on resnet18")
        return orig_predict(**kwargs)

    def _failing_gradcam(**kwargs):
        if kwargs["entry"].registration.model_id == "densenet121":
            raise RuntimeError("Simulated Grad-CAM crash on densenet121")
        return orig_gradcam(**kwargs)

    monkeypatch.setattr(pipeline_mod, "predict_single", _failing_predict)
    monkeypatch.setattr(pipeline_mod, "explain_gradcam", _failing_gradcam)

    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=[ModelId.RESNET18, ModelId.DENSENET121, ModelId.VGG16],
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )

    assert resp.status == "partial_success"
    assert resp.predictions["resnet18"].status == "failed"
    assert resp.predictions["densenet121"].status == "success"
    assert resp.predictions["vgg16"].status == "success"
    assert len(transitions) == 3

    for loaded_model, prior_alive in transitions:
        for prev_id, entry_alive, model_alive in prior_alive:
            assert entry_alive is False, f"{prev_id} entry retained after failure before {loaded_model}"
            assert model_alive is False, f"{prev_id} model retained after failure before {loaded_model}"

    gc.collect()
    assert all(entry_ref() is None and model_ref() is None for _, entry_ref, model_ref in created_refs)


def test_inf002_repeated_uncached_comparative_runs_keep_zero_retained_models(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
) -> None:
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=False,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=cfg)
    transitions, created_refs = _install_instrumented_loader(reg)
    pipeline = RadiLensPipeline(config=cfg, registry=reg)

    req = AnalysisRequest(
        mode=AnalysisMode.COMPARATIVE,
        model_ids=[ModelId.RESNET18, ModelId.DENSENET121, ModelId.VGG16, ModelId.DAVIT_TINY],
        explanations=[XAITechnique.GRADCAM],
        run_segmentation=False,
        save_artifacts=False,
    )

    for _run in range(3):
        resp = pipeline.analyze(synthetic_png_bytes, req, trusted_reviewed_input=True)
        assert resp.status == "success"
        gc.collect()
        assert all(entry_ref() is None and model_ref() is None for _, entry_ref, model_ref in created_refs)
        assert reg.cached_model_ids() == []

    assert len(transitions) == 12
    for loaded_model, prior_alive in transitions:
        for prev_id, entry_alive, model_alive in prior_alive:
            assert entry_alive is False and model_alive is False, (
                f"{prev_id} stayed alive before {loaded_model}"
            )


def test_inf002_real_checkpoints_uncached_comparative_releases_before_next_load(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    """Integration proof with the four real checkpoints in models/."""
    uncached_cfg = EngineConfig(
        device_preference="cpu",
        models_dir=research_config.models_dir,
        outputs_dir=research_config.outputs_dir,
        cache_models=False,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=uncached_cfg)
    orig_load = reg._load_fresh_entry
    real_refs: list[tuple[str, weakref.ref, weakref.ref]] = []
    transition_checks: list[tuple[str, list[tuple[str, bool, bool]]]] = []

    def _spy_real_load(model_id: str, device_override: str | None = None):
        gc.collect()
        transition_checks.append(
            (
                model_id,
                [(pid, er() is not None, mr() is not None) for pid, er, mr in real_refs],
            )
        )
        entry, key = orig_load(model_id, device_override=device_override)
        real_refs.append((model_id, weakref.ref(entry), weakref.ref(entry.model)))
        return entry, key

    reg._load_fresh_entry = _spy_real_load  # type: ignore[method-assign]
    pipeline = RadiLensPipeline(config=uncached_cfg, registry=reg)
    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=[ModelId.RESNET18, ModelId.DENSENET121, ModelId.VGG16, ModelId.DAVIT_TINY],
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )

    assert resp.status == "success"
    assert len(transition_checks) == 4
    for next_id, prior_states in transition_checks:
        for prev_id, entry_alive, model_alive in prior_states:
            assert entry_alive is False, f"Real entry {prev_id} alive before loading {next_id}"
            assert model_alive is False, f"Real model {prev_id} alive before loading {next_id}"

    gc.collect()
    assert all(er() is None and mr() is None for _, er, mr in real_refs)
    assert reg.cached_model_ids() == []


# ---------------------------------------------------------------------------
# INF-003: Single-flight loading, bounded capacity, and lease concurrency tests
# ---------------------------------------------------------------------------


def test_inf003_single_flight_concurrent_same_model_loads_once_and_shares_instance(
    tmp_path: Path,
) -> None:
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=2,
        cache_wait_timeout_seconds=2.0,
    )
    reg = ModelRegistry(config=cfg)
    load_counts: dict[str, int] = {}
    count_lock = threading.Lock()
    load_started = threading.Event()
    allow_load_finish = threading.Event()

    def _controlled_load(model_id: str, device_override: str | None = None):
        with count_lock:
            load_counts[model_id] = load_counts.get(model_id, 0) + 1
        load_started.set()
        assert allow_load_finish.wait(timeout=3.0)
        return _make_tiny_entry(model_id, "cpu")

    reg._load_fresh_entry = _controlled_load  # type: ignore[method-assign]

    num_threads = 6
    barrier = threading.Barrier(num_threads)
    returned_model_ids: list[int] = []
    observed_cache_lens: list[int] = []

    def _worker(idx: int) -> int:
        barrier.wait(timeout=3.0)
        if idx == 0:
            # Hold load slightly so all 5 peers hit _inflight before load completes
            assert load_started.wait(timeout=3.0)
            time.sleep(0.05)
            allow_load_finish.set()
        with reg.acquire_model("resnet18") as entry:
            observed_cache_lens.append(len(reg.cached_model_ids()))
            return id(entry.model)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        returned_model_ids = list(pool.map(_worker, range(num_threads)))

    assert load_counts == {"resnet18": 1}
    assert len(set(returned_model_ids)) == 1
    assert all(n <= 2 for n in observed_cache_lens)
    assert reg.inflight_load_keys() == []
    assert reg.active_lease_count("resnet18") == 0

    # Also verify concurrent unleased get_model() single-flight behavior
    load_started.clear()
    allow_load_finish.clear()

    def _worker_get(idx: int) -> int:
        barrier.wait(timeout=3.0)
        if idx == 0:
            assert load_started.wait(timeout=3.0)
            time.sleep(0.05)
            allow_load_finish.set()
        entry = reg.get_model("densenet121")
        return id(entry.model)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        get_ids = list(pool.map(_worker_get, range(num_threads)))

    assert load_counts["densenet121"] == 1
    assert len(set(get_ids)) == 1
    assert reg.inflight_load_keys() == []


def test_inf003_single_flight_failure_propagates_clears_inflight_and_allows_retry(
    tmp_path: Path,
) -> None:
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=2,
        cache_wait_timeout_seconds=2.0,
    )
    reg = ModelRegistry(config=cfg)
    attempt = {"count": 0}
    attempt_lock = threading.Lock()
    load_started = threading.Event()
    release_failure = threading.Event()

    def _flaky_load(model_id: str, device_override: str | None = None):
        with attempt_lock:
            attempt["count"] += 1
            cur = attempt["count"]
        if cur == 1:
            load_started.set()
            assert release_failure.wait(timeout=3.0)
            raise RuntimeError("Transient checkpoint read failure")
        return _make_tiny_entry(model_id, "cpu")

    reg._load_fresh_entry = _flaky_load  # type: ignore[method-assign]

    num_threads = 4
    barrier = threading.Barrier(num_threads)

    def _attempt(idx: int) -> str:
        barrier.wait(timeout=3.0)
        if idx == 0:
            assert load_started.wait(timeout=3.0)
            time.sleep(0.05)
            release_failure.set()
        try:
            with reg.acquire_model("resnet18"):
                return "ok"
        except RuntimeError as exc:
            return f"err:{exc}"

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        outcomes = list(pool.map(_attempt, range(num_threads)))

    assert attempt["count"] == 1
    assert all(o == "err:Transient checkpoint read failure" for o in outcomes)
    assert reg.inflight_load_keys() == []
    assert reg.is_loaded("resnet18") is False

    # Retry after failure succeeds cleanly
    with reg.acquire_model("resnet18") as entry:
        assert entry.registration.model_id == "resnet18"
    assert attempt["count"] == 2
    assert reg.inflight_load_keys() == []
    assert reg.is_loaded("resnet18") is True


def test_inf003_cpu_fallback_deduplication_and_inflight_join_under_tight_capacity(
    tmp_path: Path,
) -> None:
    # Part A: Two threads waiting on capacity (max_cached_models=1) for the SAME model join single-flight
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=1,
        cache_wait_timeout_seconds=0.15,
    )
    reg = ModelRegistry(config=cfg)
    load_counts: dict[str, int] = {}

    def _slow_load(model_id: str, device_override: str | None = None):
        load_counts[model_id] = load_counts.get(model_id, 0) + 1
        if model_id == "resnet18":
            time.sleep(0.08)
        return _make_tiny_entry(model_id, "cpu")

    reg._load_fresh_entry = _slow_load  # type: ignore[method-assign]

    waiter_barrier = threading.Barrier(2)
    lease_held = threading.Event()

    def _lease_holder() -> None:
        with reg.acquire_model("densenet121"):
            lease_held.set()
            time.sleep(0.04)

    def _concurrent_resnet(_idx: int) -> int:
        assert lease_held.wait(timeout=2.0)
        waiter_barrier.wait(timeout=2.0)
        with reg.acquire_model("resnet18") as entry:
            return id(entry.model)

    with ThreadPoolExecutor(max_workers=3) as pool:
        holder_fut = pool.submit(_lease_holder)
        f1 = pool.submit(_concurrent_resnet, 0)
        f2 = pool.submit(_concurrent_resnet, 1)
        holder_fut.result(timeout=3.0)
        id1 = f1.result(timeout=3.0)
        id2 = f2.result(timeout=3.0)

    assert id1 == id2
    assert load_counts["resnet18"] == 1
    assert len(reg.cached_model_ids()) == 1

    # Part B: Fallback actual_key deduplication (simulated device='mps' falling back to 'cpu')
    cfg_b = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=2,
    )
    reg_b = ModelRegistry(config=cfg_b)
    reg_b._load_fresh_entry = lambda mid, device_override=None: _make_tiny_entry(mid, "cpu")  # type: ignore[method-assign]

    cpu_entry = reg_b.get_model("resnet18", device_override="cpu")
    import backend.ml.registry as registry_mod

    orig_resolve = registry_mod.resolve_device
    try:
        registry_mod.resolve_device = lambda pref="cpu": torch.device("mps") if pref == "mps" else orig_resolve(pref)
        fallback_entry = reg_b.get_model("resnet18", device_override="mps")
    finally:
        registry_mod.resolve_device = orig_resolve

    assert fallback_entry.model is cpu_entry.model
    assert reg_b.cached_model_ids() == ["resnet18:cpu"]
    assert reg_b.inflight_load_keys() == []


def test_inf003_cache_capacity_never_exceeded_bounded_wait_succeeds_and_times_out(
    tmp_path: Path,
) -> None:
    # 1. Bounded wait succeeds when active lease releases before timeout
    cfg_ok = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=1,
        cache_wait_timeout_seconds=1.5,
    )
    reg_ok = ModelRegistry(config=cfg_ok)
    reg_ok._load_fresh_entry = lambda mid, device_override=None: _make_tiny_entry(mid, "cpu")  # type: ignore[method-assign]

    holder_ready = threading.Event()

    def _hold_briefly() -> None:
        with reg_ok.acquire_model("resnet18"):
            holder_ready.set()
            time.sleep(0.08)

    def _wait_and_acquire() -> bool:
        with reg_ok.acquire_model("densenet121") as entry:
            return entry.registration.model_id == "densenet121"

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_hold = pool.submit(_hold_briefly)
        assert holder_ready.wait(timeout=2.0)
        f_next = pool.submit(_wait_and_acquire)
        assert f_next.result(timeout=3.0) is True
        f_hold.result(timeout=3.0)

    assert len(reg_ok.cached_model_ids()) == 1
    assert reg_ok.cached_model_ids() == ["densenet121:cpu"]
    assert reg_ok.active_lease_count("densenet121") == 0

    # 2. Bounded wait raises CacheCapacityError cleanly on timeout without evicting active lease
    cfg_timeout = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=1,
        cache_wait_timeout_seconds=0.05,
    )
    reg_timeout = ModelRegistry(config=cfg_timeout)
    reg_timeout._load_fresh_entry = lambda mid, device_override=None: _make_tiny_entry(mid, "cpu")  # type: ignore[method-assign]

    with reg_timeout.acquire_model("resnet18"):
        t0 = time.monotonic()
        with pytest.raises(CacheCapacityError):
            with reg_timeout.acquire_model("densenet121"):
                pass
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.04
        assert reg_timeout.cached_model_ids() == ["resnet18:cpu"]
        assert reg_timeout.active_lease_count("resnet18") == 1

    assert reg_timeout.active_lease_count("resnet18") == 0
    assert reg_timeout.inflight_load_keys() == []


def test_inf003_active_lease_never_evicted_and_lru_order_and_deferred_clear(
    tmp_path: Path,
) -> None:
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=2,
        cache_wait_timeout_seconds=0.5,
    )
    reg = ModelRegistry(config=cfg)
    reg._load_fresh_entry = lambda mid, device_override=None: _make_tiny_entry(mid, "cpu")  # type: ignore[method-assign]

    reg.get_model("resnet18")
    reg.get_model("densenet121")
    assert reg.cached_model_ids() == ["resnet18:cpu", "densenet121:cpu"]

    # Refreshing resnet18 updates LRU order so densenet121 becomes oldest
    reg.get_model("resnet18")
    assert reg.cached_model_ids() == ["densenet121:cpu", "resnet18:cpu"]

    # Loading vgg16 evicts densenet121 (LRU), preserving resnet18
    reg.get_model("vgg16")
    assert reg.cached_model_ids() == ["resnet18:cpu", "vgg16:cpu"]

    # Active leases protect both cached entries across clear_cache(), then evict on exit
    with reg.acquire_model("resnet18"):
        with reg.acquire_model("vgg16"):
            reg.clear_cache()
            assert reg.is_loaded("resnet18") is True
            assert reg.is_loaded("vgg16") is True
        assert reg.is_loaded("vgg16") is False
        assert reg.is_loaded("resnet18") is True

    assert reg.cached_model_ids() == []
    assert reg.active_lease_count("resnet18") == 0
    assert reg.active_lease_count("vgg16") == 0


def test_inf003_zero_capacity_and_concurrent_shared_inference_gradcam_no_deadlock(
    tmp_path: Path,
    synthetic_image: Image.Image,
) -> None:
    # Zero capacity behaves cleanly as uncached
    cfg_zero = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=0,
    )
    reg_zero = ModelRegistry(config=cfg_zero)
    reg_zero._load_fresh_entry = lambda mid, device_override=None: _make_tiny_entry(mid, "cpu")  # type: ignore[method-assign]

    with reg_zero.acquire_model("resnet18") as e1:
        assert e1.registration.model_id == "resnet18"
        assert reg_zero.cached_model_ids() == []
    assert reg_zero.active_lease_count("resnet18") == 0

    # Concurrent multi-threaded lease + classification + Grad-CAM across bounded cache
    cfg_conc = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        max_cached_models=2,
        cache_wait_timeout_seconds=5.0,
    )
    reg_conc = ModelRegistry(config=cfg_conc)
    reg_conc._load_fresh_entry = lambda mid, device_override=None: _make_tiny_entry(mid, "cpu")  # type: ignore[method-assign]

    models_cycle = ["resnet18", "densenet121", "resnet18", "vgg16", "densenet121", "vgg16"]
    barrier = threading.Barrier(len(models_cycle))

    def _run_worker(model_id: str) -> tuple[str, str]:
        barrier.wait(timeout=3.0)
        with reg_conc.acquire_model(model_id) as entry:
            assert len(reg_conc.cached_model_ids()) <= 2
            tensor, _, _ = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)
            pred = predict_single(entry=entry, input_tensor=tensor)
            exp = explain_gradcam(
                entry=entry,
                input_tensor=tensor,
                original_image=synthetic_image,
                target_class_index=1,
                save_artifacts=False,
                config=cfg_conc,
            )
            return pred.status, exp.status

    with ThreadPoolExecutor(max_workers=len(models_cycle)) as pool:
        results = list(pool.map(_run_worker, models_cycle))

    assert all(p == "success" and x == "success" for p, x in results)
    assert len(reg_conc.cached_model_ids()) <= 2
    assert reg_conc.inflight_load_keys() == []
    for mid in ("resnet18", "densenet121", "vgg16"):
        assert reg_conc.active_lease_count(mid) == 0
