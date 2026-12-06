"""Phase 1.1 regression tests for chest X-ray suitability and segmentation quality gating."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter, evaluate_mask_quality
from backend.ml.suitability import ChestXRaySuitabilityAssessor
from backend.schemas import AnalysisMode, AnalysisRequest, SuitabilityOutcome


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── 1. Suitability assessment ─────────────────────────────────────────────────

def test_suitability_rejects_blank_underexposed_overexposed_degraded_and_color_images() -> None:
    assessor = ChestXRaySuitabilityAssessor()

    # Blank uniform image
    blank = Image.new("RGB", (128, 128), color=(128, 128, 128))
    res_blank = assessor.assess(blank)
    assert res_blank.outcome == SuitabilityOutcome.REJECTED
    assert res_blank.permitted_to_proceed is False
    assert any("BLANK_OR_CONSTANT_IMAGE" in r for r in res_blank.reasons)

    # Extreme underexposure
    dark = Image.fromarray(np.full((128, 128), 3, dtype=np.uint8), mode="L").convert("RGB")
    res_dark = assessor.assess(dark)
    assert res_dark.outcome == SuitabilityOutcome.REJECTED
    assert any("EXTREME_UNDEREXPOSURE" in r for r in res_dark.reasons)

    # Extreme overexposure
    bright = Image.fromarray(np.full((128, 128), 250, dtype=np.uint8), mode="L").convert("RGB")
    res_bright = assessor.assess(bright)
    assert res_bright.outcome == SuitabilityOutcome.REJECTED
    assert any("EXTREME_OVEREXPOSURE" in r for r in res_bright.reasons)

    # Extremely low-contrast degraded image (range 16: passes blank >10, fails contrast <20)
    low_c_arr = np.tile(np.linspace(110, 126, 128, dtype=np.uint8), (128, 1))
    low_c = Image.fromarray(low_c_arr, mode="L").convert("RGB")
    res_low = assessor.assess(low_c)
    assert res_low.outcome == SuitabilityOutcome.REJECTED
    assert any("LOW_CONTRAST_OR_DEGRADED" in r for r in res_low.reasons)

    # Unrelated colorful RGB photograph
    rgb_arr = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb_arr[:, :64, 0] = 220
    rgb_arr[:, 64:, 2] = 210
    rgb_arr[:, :, 1] = 60
    color_img = Image.fromarray(rgb_arr, mode="RGB")
    res_color = assessor.assess(color_img)
    assert res_color.outcome == SuitabilityOutcome.REJECTED
    assert any("NON_RADIOGRAPH_COLOR_IMAGE" in r for r in res_color.reasons)


def test_suitability_uncertain_blocked_by_default_and_cannot_be_bypassed_by_request(
    shared_config: EngineConfig,
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    # Even with is_synthetic_test_input=True in request, default server config blocks UNCERTAIN inputs.
    strict_pipeline = RadiLensPipeline(
        config=shared_config,
        registry=ModelRegistry(config=shared_config),
        segmenter=LungSegmenter(config=shared_config),
    )
    blocked = strict_pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert blocked.status == "failed"
    assert blocked.suitability is not None
    assert blocked.suitability.outcome == SuitabilityOutcome.UNCERTAIN
    assert blocked.suitability.permitted_to_proceed is False
    assert blocked.predictions == {}

    # Server-side research_config permits UNCERTAIN but marks output unvalidated.
    research_pipeline = RadiLensPipeline(
        config=research_config,
        registry=ModelRegistry(config=research_config),
        segmenter=LungSegmenter(config=research_config),
    )
    allowed = research_pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert allowed.status == "success"
    assert allowed.unvalidated_research_output is True

    # REJECTED inputs remain blocked even under server-side allow_uncertain_inputs=True!
    blank_bytes = _to_png_bytes(Image.new("RGB", (128, 128), color=(0, 0, 0)))
    rejected = research_pipeline.analyze(
        blank_bytes,
        AnalysisRequest(mode=AnalysisMode.QUICK, run_segmentation=False, save_artifacts=False),
    trusted_reviewed_input=True,
    )
    assert rejected.status == "failed"
    assert rejected.suitability is not None
    assert rejected.suitability.outcome == SuitabilityOutcome.REJECTED
    assert rejected.predictions == {}


# ── 2. Segmentation quality gating & fallback policies ────────────────────────

def test_evaluate_mask_quality_catches_invalid_empty_implausible_and_overlapping_masks(
    shared_config: EngineConfig,
) -> None:
    shape = (100, 100)

    # Empty masks
    zeros = np.zeros(shape, dtype=np.uint8)
    q_empty = evaluate_mask_quality(zeros, zeros, zeros, shape, shared_config)
    assert q_empty.non_empty is False
    assert q_empty.plausible_coverage is False

    # Wrong dimensions
    q_dim = evaluate_mask_quality(np.zeros((50, 50), dtype=np.uint8), zeros, zeros, shape, shared_config)
    assert q_dim.dimensions_valid is False

    # Non-finite probs
    q_nan = evaluate_mask_quality(zeros, zeros, zeros, shape, shared_config, probs_finite=False)
    assert q_nan.values_finite is False

    # Implausible coverage (>85%)
    ones = np.ones(shape, dtype=np.uint8)
    q_over = evaluate_mask_quality(ones, zeros, ones, shape, shared_config)
    assert q_over.plausible_coverage is False
    assert q_over.right_lung_present is False

    # Excessive overlap (>20%)
    left = np.zeros(shape, dtype=np.uint8)
    right = np.zeros(shape, dtype=np.uint8)
    left[20:70, 20:60] = 1
    right[20:70, 30:70] = 1
    comb = np.logical_or(left > 0, right > 0).astype(np.uint8)
    q_overlap = evaluate_mask_quality(left, right, comb, shape, shared_config)
    assert q_overlap.plausible_geometry is False
    assert q_overlap.lung_overlap_ratio > shared_config.max_lung_overlap_ratio


def test_lung_focused_gating_and_explicit_fallback_policies(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    class _EmptyPSPNet:
        targets = [f"t{i}" for i in range(4)] + ["Left Lung", "Right Lung"] + [f"t{i}" for i in range(6, 14)]

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((1, 14, 512, 512), -12.0, dtype=torch.float32)

    # Policy A: segmentation_fallback_policy="fail" blocks lung-focused classification
    fail_cfg = EngineConfig(
        models_dir=research_config.models_dir,
        outputs_dir=research_config.outputs_dir,
        allow_uncertain_inputs=True,
        segmentation_fallback_policy="fail",
    )
    seg_empty = LungSegmenter(config=fail_cfg)
    seg_empty._model = _EmptyPSPNet()  # type: ignore[assignment]
    pipe_fail = RadiLensPipeline(
        config=fail_cfg,
        registry=ModelRegistry(config=fail_cfg),
        segmenter=seg_empty,
    )
    resp_fail = pipe_fail.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=True,
            use_lung_focused_input=True,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert resp_fail.status == "failed"
    assert resp_fail.segmentation is not None and resp_fail.segmentation.status == "degraded"
    assert resp_fail.predictions == {}
    assert resp_fail.segmentation_fallback_applied is False

    # Policy B: segmentation_fallback_policy="fallback_to_original" explicitly records fallback
    fb_cfg = EngineConfig(
        models_dir=research_config.models_dir,
        outputs_dir=research_config.outputs_dir,
        allow_uncertain_inputs=True,
        segmentation_fallback_policy="fallback_to_original",
    )
    seg_empty_fb = LungSegmenter(config=fb_cfg)
    seg_empty_fb._model = _EmptyPSPNet()  # type: ignore[assignment]
    pipe_fb = RadiLensPipeline(
        config=fb_cfg,
        registry=ModelRegistry(config=fb_cfg),
        segmenter=seg_empty_fb,
    )
    resp_fb = pipe_fb.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=True,
            use_lung_focused_input=True,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert resp_fb.status == "partial_success"
    assert resp_fb.segmentation_fallback_applied is True
    assert resp_fb.predictions["resnet18"].used_lung_focused_input is False
    assert resp_fb.predictions["resnet18"].actual_input_used == "original_image_fallback"

    # Policy C: original-image classification remains isolated when segmentation fails
    resp_orig = pipe_fail.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=True,
            use_lung_focused_input=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert resp_orig.status == "partial_success"
    assert resp_orig.predictions["resnet18"].status == "success"
