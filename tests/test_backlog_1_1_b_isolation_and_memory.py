"""Phase 1.1.B targeted regression tests for INF-004 (exception isolation) and INF-005 (bounded suitability memory)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import SegmentationBundle
from backend.ml.suitability import ChestXRaySuitabilityAssessor
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    ModelId,
    SegmentationResult,
    SuitabilityOutcome,
    XAITechnique,
)


def _make_grayscale_xray_like_image(width: int, height: int) -> Image.Image:
    """Create a fast synthetic grayscale radiograph-like RGB image at arbitrary resolution."""
    yy, xx = np.mgrid[0:height, 0:width]
    canvas = np.full((height, width), 175, dtype=np.uint8)
    left_lung = ((xx - width * 0.34) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    right_lung = ((xx - width * 0.66) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    canvas[left_lung] = 45
    canvas[right_lung] = 55
    return Image.fromarray(canvas, mode="L").convert("RGB")


# ---------------------------------------------------------------------------
# INF-004: Stage-specific exception isolation
# ---------------------------------------------------------------------------


def test_inf004_suitability_exception_returns_structured_failure_and_blocks_classification(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = ModelRegistry(config=research_config)
    pipeline = RadiLensPipeline(config=research_config, registry=reg)

    acquire_called = False
    segment_called = False

    def _boom_suitability(*_args, **_kwargs):
        raise RuntimeError("Suitability failure at /private/secret/suitability.py")

    def _spy_acquire(*_args, **_kwargs):
        nonlocal acquire_called
        acquire_called = True
        raise AssertionError("Classifier acquisition must not run when suitability fails.")

    def _spy_segment(*_args, **_kwargs):
        nonlocal segment_called
        segment_called = True
        raise AssertionError("Segmentation must not run when suitability fails.")

    monkeypatch.setattr(pipeline.suitability_assessor, "assess", _boom_suitability)
    monkeypatch.setattr(pipeline.registry, "acquire_model", _spy_acquire)
    monkeypatch.setattr(pipeline.segmenter, "segment", _spy_segment)

    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )

    assert acquire_called is False
    assert segment_called is False
    assert resp.status == "failed"
    assert resp.predictions == {}
    assert resp.explanations == []
    assert resp.suitability is not None
    assert resp.suitability.outcome == SuitabilityOutcome.REJECTED
    assert resp.suitability.permitted_to_proceed is False
    assert resp.suitability.radiographic_verification_status == "SUITABILITY_ASSESSMENT_ERROR"
    assert "suitability" in resp.operations_summary["failed"]
    assert "classification:resnet18" in resp.operations_summary["skipped"]
    assert any("suitability:" in err for err in resp.errors)
    assert all("/private/secret" not in err for err in resp.errors)


def test_inf004_severity_exception_preserves_predictions_and_xai_as_partial_success(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = ModelRegistry(config=research_config)
    pipeline = RadiLensPipeline(config=research_config, registry=reg)

    def _boom_severity(*_args, **_kwargs):
        raise RuntimeError("Severity math failure at /secret/severity_internal.py")

    monkeypatch.setattr(pipeline.severity_assessor, "evaluate", _boom_severity)

    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )

    assert resp.status == "partial_success"
    assert resp.predictions["resnet18"].status == "success"
    assert len(resp.explanations) == 1
    assert resp.explanations[0].status == "success"
    assert resp.severity is not None
    assert resp.severity.status == "failed"
    assert resp.severity.error is not None
    assert "/secret/" not in resp.severity.error
    assert "severity" in resp.operations_summary["failed"]
    assert "classification:resnet18" in resp.operations_summary["executed"]
    assert any("severity:" in err for err in resp.errors)


def test_inf004_attribution_proxy_exception_isolated_while_severity_and_predictions_succeed(
    tmp_path: Path,
    synthetic_image: Image.Image,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        device_preference="cpu",
        outputs_dir=tmp_path / "outputs",
        cache_models=True,
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=cfg)
    pipeline = RadiLensPipeline(config=cfg, registry=reg)

    mock_mask = np.ones((synthetic_image.height, synthetic_image.width), dtype=np.uint8)
    monkeypatch.setattr(
        pipeline.segmenter,
        "segment",
        lambda *_args, **_kwargs: SegmentationBundle(
            result=SegmentationResult(status="success", original_size=synthetic_image.size),
            combined_mask=mock_mask,
        ),
    )

    proxy_called = False
    import backend.ml.pipeline as pipeline_mod

    def _boom_proxy(**_kwargs):
        nonlocal proxy_called
        proxy_called = True
        raise ValueError("Injected proxy failure at /internal/proxy_calc.py")

    monkeypatch.setattr(pipeline_mod, "compute_attribution_coverage_proxy", _boom_proxy)

    cand_mask = np.zeros((synthetic_image.height, synthetic_image.width), dtype=np.uint8)
    cand_mask[40:80, 50:100] = 1

    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=True,
            compute_attribution_proxy=True,
            is_synthetic_test_input=True,
        ),
        candidate_region_mask=cand_mask,
        candidate_mask_source="unit_test_roi",
        candidate_coordinate_frame="original_normalized_image",
    trusted_reviewed_input=True,
    )

    assert proxy_called is True
    assert resp.status == "partial_success"
    assert resp.predictions["resnet18"].status == "success"
    assert len(resp.explanations) == 1 and resp.explanations[0].status == "success"
    assert resp.severity is not None
    assert resp.severity.status == "success"
    assert resp.severity.attribution_proxy is None
    assert "attribution_proxy" in resp.operations_summary["failed"]
    assert "severity" in resp.operations_summary["executed"]
    assert any("attribution_proxy:" in err for err in resp.errors)
    assert all("/internal/" not in err for err in resp.errors)
    assert any("attribution coverage proxy failed" in w for w in resp.warnings)


# ---------------------------------------------------------------------------
# INF-005: Bounded-resolution memory-efficient suitability assessment
# ---------------------------------------------------------------------------


def test_inf005_large_image_resized_before_numpy_conversion_and_original_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large_img = _make_grayscale_xray_like_image(4096, 2048)
    assessor = ChestXRaySuitabilityAssessor()

    observed_arrays: list[tuple[tuple[int, ...], str]] = []
    orig_asarray = np.asarray

    def _spy_asarray(obj, dtype=None, *args, **kwargs):
        arr = orig_asarray(obj, dtype=dtype, *args, **kwargs)
        observed_arrays.append((arr.shape, str(arr.dtype)))
        return arr

    monkeypatch.setattr("backend.ml.suitability.np.asarray", _spy_asarray)
    res = assessor.assess(large_img)

    # Resizing happened BEFORE NumPy conversion, using bounded <= 1024 uint8 arrays
    assert observed_arrays, "Expected suitability metric computation to convert bounded images."
    for shape, dtype_str in observed_arrays:
        assert max(shape[:2]) <= 1024, f"Unbounded full-resolution array allocated: {shape}"
        assert dtype_str == "uint8", f"Expected uint8 suitability array, got {dtype_str}"

    assert res.original_dimensions == (4096, 2048)
    assert res.assessment_dimensions == (1024, 512)
    assert res.downsampled_for_assessment is True
    assert large_img.size == (4096, 2048)
    assert res.outcome == SuitabilityOutcome.UNCERTAIN
    assert any("1024 px" in lim and "approximate" in lim for lim in res.limitations)


def test_inf005_small_image_not_unnecessarily_resized(
    synthetic_image: Image.Image,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assessor = ChestXRaySuitabilityAssessor()
    resize_calls = 0
    orig_resize = Image.Image.resize

    def _spy_resize(self, size, *args, **kwargs):
        nonlocal resize_calls
        resize_calls += 1
        return orig_resize(self, size, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", _spy_resize)
    res = assessor.assess(synthetic_image)

    assert resize_calls == 0
    assert res.original_dimensions == synthetic_image.size
    assert res.assessment_dimensions == synthetic_image.size
    assert res.downsampled_for_assessment is False
    assert res.outcome == SuitabilityOutcome.UNCERTAIN


def test_inf005_rejection_and_conservative_gating_and_research_override_preserved(
    research_config: EngineConfig,
) -> None:
    strict_assessor = ChestXRaySuitabilityAssessor(
        config=EngineConfig(allow_uncertain_inputs=False)
    )
    research_assessor = ChestXRaySuitabilityAssessor(config=research_config)

    # Large blank uniform image (>1024 px) stays REJECTED under both configs
    large_blank = Image.new("RGB", (2048, 2048), color=(128, 128, 128))
    blank_res = research_assessor.assess(large_blank)
    assert blank_res.outcome == SuitabilityOutcome.REJECTED
    assert blank_res.permitted_to_proceed is False
    assert blank_res.downsampled_for_assessment is True
    assert blank_res.assessment_dimensions == (1024, 1024)
    assert any("BLANK_OR_CONSTANT_IMAGE" in r for r in blank_res.reasons)

    # Large chromatic image (>1024 px) stays REJECTED under both configs
    color_arr = np.zeros((1600, 2400, 3), dtype=np.uint8)
    color_arr[:, :1200, 0] = 220
    color_arr[:, 1200:, 2] = 210
    color_arr[:, :, 1] = 55
    large_color = Image.fromarray(color_arr, mode="RGB")
    color_res = research_assessor.assess(large_color)
    assert color_res.outcome == SuitabilityOutcome.REJECTED
    assert color_res.permitted_to_proceed is False
    assert color_res.assessment_dimensions == (1024, 683)
    assert any("NON_RADIOGRAPH_COLOR_IMAGE" in r for r in color_res.reasons)

    # Quality-passing large grayscale image remains UNCERTAIN; gated strictly by server config
    large_gray = _make_grayscale_xray_like_image(2048, 1536)
    strict_res = strict_assessor.assess(large_gray)
    research_res = research_assessor.assess(large_gray)
    assert strict_res.outcome == SuitabilityOutcome.UNCERTAIN
    assert strict_res.permitted_to_proceed is False
    assert research_res.outcome == SuitabilityOutcome.UNCERTAIN
    assert research_res.permitted_to_proceed is True

    # Pipeline keeps original validated image dimensions intact end-to-end while downsampling only suitability
    buf = io.BytesIO()
    large_gray.save(buf, format="PNG")
    large_bytes = buf.getvalue()

    pipeline = RadiLensPipeline(config=research_config, registry=ModelRegistry(config=research_config))
    resp = pipeline.analyze(
        large_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.RESNET18,
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert resp.status == "success"
    assert resp.validation.original_width == 2048
    assert resp.validation.original_height == 1536
    assert resp.suitability is not None
    assert resp.suitability.original_dimensions == (2048, 1536)
    assert resp.suitability.assessment_dimensions == (1024, 768)
    assert resp.suitability.downsampled_for_assessment is True
