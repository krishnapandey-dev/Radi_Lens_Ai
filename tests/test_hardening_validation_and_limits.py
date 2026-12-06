"""Phase 1.1 regression tests for strict request validation, resource limits, and secure image decoding."""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.security import ResourceBudgetError, validate_request_budget
from backend.ml.validation import validate_and_load_image
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique


# ── 1. Request validation ─────────────────────────────────────────────────────

def test_request_rejects_unsupported_and_invalid_parameters() -> None:
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"primary_model_id": "unknown_net"})

    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"model_ids": ["resnet18", "unknown_net"]})

    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"model_ids": []})

    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"model_ids": ["resnet18", "resnet18"]})

    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"explanations": ["gradcam", "gradcam"]})

    for bad_idx in (-1, 2, 99, True):
        with pytest.raises(ValidationError):
            AnalysisRequest.model_validate({"target_class_index": bad_idx})

    for bad_num in (0, -5, True):
        with pytest.raises(ValidationError):
            AnalysisRequest.model_validate({"lime_num_samples": bad_num})

    # Extra unknown fields forbidden
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"bypass_validation": True})


def test_request_rejects_contradictory_and_incompatible_modes() -> None:
    # Quick mode cannot accept >1 model or non-gradcam XAI
    with pytest.raises(ValidationError):
        AnalysisRequest(mode=AnalysisMode.QUICK, model_ids=[ModelId.RESNET18, ModelId.VGG16])

    with pytest.raises(ValidationError):
        AnalysisRequest(mode=AnalysisMode.QUICK, explanations=[XAITechnique.SHAP])

    # Detailed mode is single-model
    with pytest.raises(ValidationError):
        AnalysisRequest(mode=AnalysisMode.DETAILED, model_ids=[ModelId.RESNET18, ModelId.DENSENET121])

    # Comparative mode requires >=2 models if model_ids is provided
    with pytest.raises(ValidationError):
        AnalysisRequest(mode=AnalysisMode.COMPARATIVE, model_ids=[ModelId.RESNET18])

    # Contradictory lung-focused input without segmentation
    with pytest.raises(ValidationError):
        AnalysisRequest(run_segmentation=False, use_lung_focused_input=True)


# ── 2. Resource controls & early rejection ────────────────────────────────────

def test_engine_config_validates_bounds() -> None:
    with pytest.raises(ValueError):
        EngineConfig(min_lime_samples=100, max_lime_samples=50)
    with pytest.raises(ValueError):
        EngineConfig(lime_num_samples=999, max_lime_samples=300)
    with pytest.raises(ValueError):
        EngineConfig(max_image_bytes=0)
    with pytest.raises(ValueError):
        EngineConfig(max_cached_models=-1)
    with pytest.raises(ValueError):
        EngineConfig(max_explanation_combinations=20)


def test_resource_budget_enforcement_and_rejection_before_model_load(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    # Excessive LIME samples
    with pytest.raises(ResourceBudgetError, match="lime_num_samples"):
        validate_request_budget(
            AnalysisRequest(mode=AnalysisMode.DETAILED, explanations=[XAITechnique.LIME], lime_num_samples=5000),
            research_config,
            ["resnet18", "densenet121", "vgg16", "davit_tiny"],
        )

    # Excessive SHAP evaluations
    with pytest.raises(ResourceBudgetError, match="shap_max_evals"):
        validate_request_budget(
            AnalysisRequest(mode=AnalysisMode.DETAILED, explanations=[XAITechnique.SHAP], shap_max_evals=1000),
            research_config,
            ["resnet18", "densenet121", "vgg16", "davit_tiny"],
        )

    # Excessive batch sizes
    with pytest.raises(ResourceBudgetError, match="lime_batch_size"):
        validate_request_budget(
            AnalysisRequest(mode=AnalysisMode.DETAILED, explanations=[XAITechnique.LIME], lime_batch_size=128),
            research_config,
            ["resnet18", "densenet121", "vgg16", "davit_tiny"],
        )

    with pytest.raises(ResourceBudgetError, match="shap_batch_size"):
        validate_request_budget(
            AnalysisRequest(mode=AnalysisMode.DETAILED, explanations=[XAITechnique.SHAP], shap_batch_size=64),
            research_config,
            ["resnet18", "densenet121", "vgg16", "davit_tiny"],
        )

    # Excessive model-XAI combinations (4 models x 2 techniques = 8 > default 4)
    with pytest.raises(ResourceBudgetError, match="combinations"):
        validate_request_budget(
            AnalysisRequest(
                mode=AnalysisMode.COMPARATIVE,
                explanations=[XAITechnique.GRADCAM, XAITechnique.LIME],
            ),
            research_config,
            ["resnet18", "densenet121", "vgg16", "davit_tiny"],
        )

    # Excessive aggregate estimated workload units
    tight_cfg = EngineConfig(
        models_dir=research_config.models_dir,
        outputs_dir=research_config.outputs_dir,
        max_explanation_combinations=8,
        max_estimated_xai_workload_units=50,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=tight_cfg)
    load_called = False

    def _spy_acquire(*args, **kwargs):
        nonlocal load_called
        load_called = True
        raise AssertionError("Model loading should never execute on budget violation")

    reg.acquire_model = _spy_acquire  # type: ignore[method-assign]
    pipeline = RadiLensPipeline(config=tight_cfg, registry=reg)
    resp = pipeline.analyze(
        synthetic_png_bytes,
        {
            "mode": "detailed",
            "explanations": ["lime"],
            "lime_num_samples": 100,
        },
    trusted_reviewed_input=True,
    )
    assert resp.status == "failed"
    assert load_called is False
    assert "workload" in resp.errors[0].lower()


# ── 3. Secure pre-decode image checks ─────────────────────────────────────────

def test_oversized_local_file_rejected_before_reading_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    big_file = tmp_path / "oversized.png"
    big_file.write_bytes(b"0" * 512)
    cfg = EngineConfig(max_image_bytes=100)

    def _fail_open(self, *args, **kwargs):
        raise AssertionError("File should not be opened/read when stat().st_size exceeds max_image_bytes")

    monkeypatch.setattr(Path, "open", _fail_open)
    res, img = validate_and_load_image(big_file, config=cfg)
    assert res.valid is False
    assert img is None
    assert "exceeds limit" in (res.error or "")


def test_oversized_dimensions_rejected_before_pixel_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (600, 600), color=(120, 120, 120)).save(buf, format="PNG")
    cfg = EngineConfig(max_image_width=512, max_image_height=512, max_image_pixels=250_000)

    def _fail_load(self):
        raise AssertionError("Image.load() must not be called when header dimensions exceed limits")

    monkeypatch.setattr(Image.Image, "load", _fail_load)
    res, img = validate_and_load_image(buf.getvalue(), config=cfg)
    assert res.valid is False
    assert img is None
    assert "exceeds limit" in (res.error or "")


def test_decompression_bomb_protected_without_disabling_global_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import PngImagePlugin

    orig_global_limit = Image.MAX_IMAGE_PIXELS
    assert orig_global_limit is not None

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(buf, format="PNG")

    def _trigger_bomb(self):
        warnings.warn("Image size exceeds limit", Image.DecompressionBombWarning)

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "verify", _trigger_bomb)
    res, img = validate_and_load_image(buf.getvalue())
    assert res.valid is False
    assert img is None
    assert "Decompression bomb rejected" in (res.error or "")
    assert Image.MAX_IMAGE_PIXELS == orig_global_limit
