"""Phase 1.1 regression tests for memory management, lease protection, concurrency, and failure isolation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from backend.config import EngineConfig
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique


def test_uncached_sequential_execution_does_not_retain_models(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    uncached_cfg = EngineConfig(
        models_dir=research_config.models_dir,
        outputs_dir=research_config.outputs_dir,
        cache_models=False,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=uncached_cfg)
    observed_cache_sizes: list[int] = []
    orig_acquire = reg.acquire_model

    from contextlib import contextmanager

    @contextmanager
    def _spy_acquire(model_id: str, device_override: str | None = None):
        with orig_acquire(model_id, device_override=device_override) as entry:
            observed_cache_sizes.append(len(reg.cached_model_ids()))
            yield entry

    reg.acquire_model = _spy_acquire  # type: ignore[method-assign]
    pipeline = RadiLensPipeline(config=uncached_cfg, registry=reg)
    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=[ModelId.RESNET18, ModelId.DENSENET121],
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert resp.status == "success"
    assert observed_cache_sizes == [0, 0]
    assert reg.cached_model_ids() == []


def test_lru_cache_eviction_and_active_lease_protection(shared_config: EngineConfig) -> None:
    lru_cfg = EngineConfig(
        models_dir=shared_config.models_dir,
        outputs_dir=shared_config.outputs_dir,
        cache_models=True,
        max_cached_models=2,
    )
    reg = ModelRegistry(config=lru_cfg)

    m1 = reg.get_model("resnet18")
    m1_again = reg.get_model("resnet18")
    assert m1.model is m1_again.model  # no duplicate copies

    reg.get_model("densenet121")
    assert len(reg.cached_model_ids()) == 2

    # Loading a 3rd model evicts the LRU model (resnet18)
    reg.get_model("davit_tiny")
    assert reg.cached_model_ids() == ["densenet121:cpu", "davit_tiny:cpu"]
    assert reg.is_loaded("resnet18") is False

    # Active lease protects densenet121 from immediate eviction
    with reg.acquire_model("densenet121"):
        assert reg.active_lease_count("densenet121") == 1
        immediate = reg.unload_model("densenet121")
        assert immediate is False
        assert reg.is_loaded("densenet121") is True

    # Deferred eviction completes as soon as lease exits
    assert reg.active_lease_count("densenet121") == 0
    assert reg.is_loaded("densenet121") is False


def test_concurrent_shared_gradcam_serialized_safely(
    shared_registry: ModelRegistry,
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    entry = shared_registry.get_model("resnet18")
    tensor, _, _ = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)

    def _run_cam(_i: int):
        return explain_gradcam(
            entry=entry,
            input_tensor=tensor,
            original_image=synthetic_image,
            target_class_index=1,
            save_artifacts=False,
            config=shared_config,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_cam, range(4)))

    assert all(r.status == "success" for r in results)


def test_xai_and_artifact_failures_are_isolated_and_paths_sanitized(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. XAI failure inside comparative run must not crash remaining models or predictions
    reg = ModelRegistry(config=research_config)
    pipeline = RadiLensPipeline(config=research_config, registry=reg)

    import backend.ml.pipeline as pipeline_mod
    orig_gradcam = pipeline_mod.explain_gradcam

    def _boom_on_densenet(**kwargs):
        if kwargs["entry"].registration.model_id == "densenet121":
            raise RuntimeError("Simulated XAI failure at /Users/secret_user/internal/file.py")
        return orig_gradcam(**kwargs)

    monkeypatch.setattr(pipeline_mod, "explain_gradcam", _boom_on_densenet)
    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=[ModelId.RESNET18, ModelId.DENSENET121],
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert resp.status == "partial_success"
    assert resp.predictions["resnet18"].status == "success"
    assert resp.predictions["densenet121"].status == "success"
    assert any(e.model_id == "resnet18" and e.status == "success" for e in resp.explanations)
    # No raw internal user paths leaked
    assert "/Users/" not in " ".join(resp.errors)

    # 2. Artifact write failure (OSError) leaves prediction and XAI attribution metrics intact
    monkeypatch.setattr(pipeline_mod, "explain_gradcam", orig_gradcam)

    def _fail_mkdir(self, *args, **kwargs):
        raise PermissionError("Read-only filesystem /Users/private/outputs")

    monkeypatch.setattr(Path, "mkdir", _fail_mkdir)
    art_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=True,
        ),
    trusted_reviewed_input=True,
    )
    assert art_resp.status == "success"
    assert art_resp.explanations[0].status == "success"
    assert art_resp.explanations[0].heatmap_path is None
    assert "artifact_save_error" in art_resp.explanations[0].configuration
    assert "/Users/" not in art_resp.explanations[0].configuration["artifact_save_error"]
    assert "operations_summary" in art_resp.model_dump()
