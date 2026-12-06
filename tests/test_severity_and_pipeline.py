"""Tests for experimental severity assessment, unified pipeline modes, failure isolation, and JSON serialization."""

from __future__ import annotations

import json

import numpy as np
import pytest

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter
from backend.ml.severity import ExperimentalAffectedAreaAssessor
from backend.schemas import AnalysisMode, AnalysisRequest, AnalysisResponse, XAITechnique


def test_experimental_severity_requires_candidate_mask_and_computes_exact_coverage() -> None:
    assessor = ExperimentalAffectedAreaAssessor()
    lung_mask = np.zeros((10, 10), dtype=np.uint8)
    lung_mask[2:8, 2:8] = 1  # 36 lung pixels

    # Without candidate mask -> unavailable, never fabricated from confidence
    res_unavail = assessor.evaluate(lung_mask, candidate_region_mask=None)
    assert res_unavail.status == "unavailable"
    assert res_unavail.experimental is True
    assert res_unavail.methodology_verified is False
    assert res_unavail.rale_inspired_score_out_of_16 is None
    assert res_unavail.severity_category == "UNAVAILABLE_EXPERIMENTAL"

    # With candidate mask covering 9 of 36 lung pixels (plus 4 outside lung that must be ignored)
    cand = np.zeros((10, 10), dtype=np.uint8)
    cand[2:5, 2:5] = 1
    cand[0:2, 0:2] = 1  # outside lung mask
    res_cov = assessor.evaluate(lung_mask, candidate_region_mask=cand, candidate_mask_source="unit_test")
    assert res_cov.status == "success"
    assert res_cov.affected_lung_percentage == pytest.approx(25.0)
    assert res_cov.rale_inspired_score_out_of_16 is None

    # Shape mismatch -> failed
    res_bad = assessor.evaluate(lung_mask, candidate_region_mask=np.zeros((5, 5), dtype=np.uint8))
    assert res_bad.status == "failed"


def test_pipeline_modes_and_structured_json_serialization(
    shared_config: EngineConfig,
    shared_registry: ModelRegistry,
    shared_segmenter: LungSegmenter,
    synthetic_png_bytes: bytes,
) -> None:
    pipeline = RadiLensPipeline(
        config=shared_config,
        registry=shared_registry,
        segmenter=shared_segmenter,
    )

    # 1. Quick mode (ResNet18 + optional Grad-CAM)
    quick_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id="resnet18",
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    )
    assert quick_resp.status == "success"
    assert list(quick_resp.predictions.keys()) == ["resnet18"]
    assert len(quick_resp.explanations) == 1
    assert quick_resp.explanations[0].technique == XAITechnique.GRADCAM
    assert quick_resp.severity is None

    # 2. Detailed mode with candidate mask
    cand = np.zeros((240, 320), dtype=np.uint8)
    cand[80:160, 100:220] = 1
    det_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id="densenet121",
            explanations=[XAITechnique.GRADCAM_PLUS],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
        candidate_region_mask=cand,
        candidate_mask_source="synthetic_roi",
    )
    assert det_resp.status == "success"
    assert det_resp.severity is not None and det_resp.severity.experimental is True

    # 3. Comparative mode across all 4 models without auto-generating all 16 XAI
    comp_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            explanations=[],
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    )
    assert comp_resp.status == "success"
    assert set(comp_resp.predictions.keys()) == {"resnet18", "densenet121", "vgg16", "davit_tiny"}
    assert comp_resp.comparison is not None
    assert comp_resp.explanations == []
    assert comp_resp.severity is not None and comp_resp.severity.status == "unavailable"

    # Pydantic JSON round-trip check
    dumped = comp_resp.model_dump_json()
    parsed = json.loads(dumped)
    rehydrated = AnalysisResponse.model_validate(parsed)
    assert rehydrated.request_id == comp_resp.request_id


def test_pipeline_handles_partial_and_total_model_failure(
    shared_config: EngineConfig,
    shared_registry: ModelRegistry,
    shared_segmenter: LungSegmenter,
    synthetic_png_bytes: bytes,
) -> None:
    pipeline = RadiLensPipeline(
        config=shared_config,
        registry=shared_registry,
        segmenter=shared_segmenter,
    )

    # Partial failure: one valid model + one unknown model
    partial = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=["resnet18", "nonexistent_model"],
            run_segmentation=False,
            save_artifacts=False,
        ),
    )
    assert partial.status == "partial_success"
    assert partial.predictions["resnet18"].status == "success"
    assert partial.predictions["nonexistent_model"].status == "failed"

    # Total model failure -> failed status
    total_fail = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id="nonexistent_model",
            run_segmentation=False,
            save_artifacts=False,
        ),
    )
    assert total_fail.status == "failed"

    # Corrupt image -> failed validation status
    bad_img = pipeline.analyze(b"corrupt", AnalysisRequest())
    assert bad_img.status == "failed"
    assert bad_img.validation.valid is False
