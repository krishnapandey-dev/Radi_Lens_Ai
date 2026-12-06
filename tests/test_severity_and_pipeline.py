"""Tests for experimental severity, unified pipeline modes, failure isolation, and JSON serialization."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter
from backend.ml.severity import ExperimentalAffectedAreaAssessor
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResponse,
    ModelId,
    XAITechnique,
)


def _plausible_segmenter(cfg: EngineConfig) -> LungSegmenter:
    """Test-only segmenter fixture producing valid lung masks on synthetic 320x240 fixtures."""
    class _PlausiblePSPNet:
        targets = [f"t{i}" for i in range(4)] + ["Left Lung", "Right Lung"] + [f"t{i}" for i in range(6, 14)]

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            logits = torch.full((1, 14, 512, 512), -10.0, dtype=torch.float32)
            logits[0, 4, 140:370, 90:210] = 10.0
            logits[0, 5, 140:370, 300:420] = 10.0
            return logits

    seg = LungSegmenter(config=cfg)
    seg._model = _PlausiblePSPNet()  # type: ignore[assignment]
    return seg


def test_experimental_severity_requires_candidate_mask_and_computes_exact_coverage() -> None:
    assessor = ExperimentalAffectedAreaAssessor()
    lung_mask = np.zeros((10, 10), dtype=np.uint8)
    lung_mask[2:8, 2:8] = 1  # 36 lung pixels

    res_unavail = assessor.evaluate(lung_mask, candidate_region_mask=None)
    assert res_unavail.status == "unavailable"
    assert res_unavail.experimental is True
    assert res_unavail.methodology_verified is False
    assert res_unavail.rale_inspired_score_out_of_16 is None
    assert res_unavail.severity_category == "UNAVAILABLE_EXPERIMENTAL"

    # Degraded segmentation must block affected-area computation
    res_degraded = assessor.evaluate(
        lung_mask,
        candidate_region_mask=np.ones((10, 10), dtype=np.uint8),
        segmentation_status="degraded",
    )
    assert res_degraded.status == "unavailable"

    cand = np.zeros((10, 10), dtype=np.uint8)
    cand[2:5, 2:5] = 1
    cand[0:2, 0:2] = 1  # outside lung mask
    res_cov = assessor.evaluate(lung_mask, candidate_region_mask=cand, candidate_mask_source="unit_test", candidate_coordinate_frame="original_normalized_image")
    assert res_cov.status == "success"
    assert res_cov.affected_lung_percentage == pytest.approx(25.0)
    assert res_cov.rale_inspired_score_out_of_16 is None

    res_bad = assessor.evaluate(lung_mask, candidate_region_mask=np.zeros((5, 5), dtype=np.uint8))
    assert res_bad.status == "failed"


def test_pipeline_modes_and_structured_json_serialization(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    # Uses server-side research_config (allow_uncertain_inputs=True) and a plausible-mask
    # segmenter fixture so synthetic pipeline mode wiring can be tested end-to-end.
    pipeline = RadiLensPipeline(
        config=research_config,
        registry=ModelRegistry(config=research_config),
        segmenter=_plausible_segmenter(research_config),
    )

    quick_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert quick_resp.status == "success"
    assert quick_resp.unvalidated_research_output is True
    assert list(quick_resp.predictions.keys()) == ["resnet18"]
    assert len(quick_resp.explanations) == 1
    assert quick_resp.explanations[0].technique == XAITechnique.GRADCAM
    assert quick_resp.severity is None

    cand = np.zeros((240, 320), dtype=np.uint8)
    cand[80:160, 100:220] = 1
    det_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.DENSENET121,
            explanations=[XAITechnique.GRADCAM_PLUS],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
        candidate_region_mask=cand,
        candidate_mask_source="synthetic_roi",
        candidate_coordinate_frame="original_normalized_image",
    trusted_reviewed_input=True,
    )
    assert det_resp.status == "success"
    assert det_resp.severity is not None and det_resp.severity.status == "success"

    comp_resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            explanations=[],
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert comp_resp.status == "success"
    assert set(comp_resp.predictions.keys()) == {"resnet18", "densenet121", "vgg16", "davit_tiny"}
    assert comp_resp.comparison is not None
    assert comp_resp.explanations == []
    assert comp_resp.severity is not None and comp_resp.severity.status == "unavailable"

    dumped = comp_resp.model_dump_json()
    rehydrated = AnalysisResponse.model_validate(json.loads(dumped))
    assert rehydrated.request_id == comp_resp.request_id


def test_pipeline_handles_partial_and_total_model_failure(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    reg = ModelRegistry(config=research_config)
    orig_acquire = reg.acquire_model

    def failing_densenet_acquire(model_id: str, device_override: str | None = None):
        if model_id == "densenet121":
            raise RuntimeError("Simulated checkpoint load failure")
        return orig_acquire(model_id, device_override=device_override)

    reg.acquire_model = failing_densenet_acquire  # type: ignore[method-assign]
    pipeline = RadiLensPipeline(
        config=research_config,
        registry=reg,
        segmenter=LungSegmenter(config=research_config),
    )

    partial = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            model_ids=[ModelId.RESNET18, ModelId.DENSENET121],
            run_segmentation=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert partial.status == "partial_success"
    assert partial.predictions["resnet18"].status == "success"
    assert partial.predictions["densenet121"].status == "failed"

    total_fail = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.DENSENET121,
            run_segmentation=False,
            save_artifacts=False,
        ),
    trusted_reviewed_input=True,
    )
    assert total_fail.status == "failed"

    bad_img = pipeline.analyze(b"corrupt", AnalysisRequest(), trusted_reviewed_input=True)
    assert bad_img.status == "failed"
    assert bad_img.validation.valid is False
