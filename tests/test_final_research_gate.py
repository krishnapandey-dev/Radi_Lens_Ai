"""Focused final research boundary tests; no diagnostic checkpoints or network required."""
import numpy as np
import pytest
import torch
from torch import nn
from pydantic import ValidationError
from backend.config import EngineConfig
from backend.ml.content_verifier import TorchXRayVisionViewVerifier
from backend.ml.suitability import ChestXRaySuitabilityAssessor
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.severity import ExperimentalAffectedAreaAssessor
from backend.schemas import AnalysisRequest, AnalysisMode, SuitabilityOutcome


class View(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.output = output
    def forward(self, x):
        return torch.tensor(self.output, dtype=torch.float32)


def test_unconfirmed_input_and_bad_view_outputs_block(synthetic_image, synthetic_png_bytes, tmp_path):
    cfg = EngineConfig(outputs_dir=tmp_path, allow_uncertain_inputs=True,
                       verifier_allow_auto_accept=True, verifier_allow_weight_download=False)
    v = TorchXRayVisionViewVerifier(cfg)
    v._model = View([[10., 0.]])
    a = ChestXRaySuitabilityAssessor(cfg, content_verifier=v)
    p = RadiLensPipeline(config=cfg, suitability_assessor=a)
    req = AnalysisRequest(mode=AnalysisMode.QUICK, run_segmentation=False, save_artifacts=False,
                          is_synthetic_test_input=True)
    assert a.assess(synthetic_image).outcome == SuitabilityOutcome.UNCERTAIN
    r = p.analyze(synthetic_png_bytes, req)
    assert r.status == "failed" and not r.predictions
    assert not r.suitability.permitted_to_proceed
    for output in ([[float("nan"), 0.]], [[1., 2., 3.]], [[0., 10.]]):
        v._model = View(output)
        r = p.analyze(synthetic_png_bytes, req, trusted_reviewed_input=True)
        assert r.status == "failed" and not r.predictions
        assert not r.suitability.permitted_to_proceed
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"trusted_reviewed_input": True})


def test_required_mask_frame_and_quick_proxy():
    a = ExperimentalAffectedAreaAssessor()
    m = np.ones((4, 4), dtype=bool)
    for frame in (None, "", "classifier_224x224"):
        r = a.evaluate(m, m, "reviewed ROI", candidate_coordinate_frame=frame)
        assert r.status == "failed" and r.affected_lung_percentage is None
    r = a.evaluate(m, m, "reviewed ROI", candidate_coordinate_frame="original_normalized_image")
    assert r.status == "success" and r.affected_lung_percentage == 100.0
    with pytest.raises(ValidationError):
        AnalysisRequest(mode=AnalysisMode.QUICK, compute_attribution_proxy=True)
