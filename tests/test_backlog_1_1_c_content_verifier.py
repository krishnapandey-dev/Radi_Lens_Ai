"""Phase 1.1.C focused regression tests for INF-001 pretrained chest view verifier and fail-closed gating."""

from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from pydantic import ValidationError

from backend.config import EngineConfig
from backend.ml.content_verifier import (
    XINARIO_DEFAULT_WEIGHTS_PATH,
    TorchXRayVisionViewVerifier,
)
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.suitability import ChestXRaySuitabilityAssessor, ConservativeUnverifiedChecker
from backend.schemas import AnalysisMode, AnalysisRequest, SuitabilityOutcome


class _StubViewModel(nn.Module):
    """Deterministic 2-logit stub mimicking TorchXRayVisionViewVerifier [Frontal, Lateral] outputs."""

    def __init__(self, frontal_logit: float, lateral_logit: float, raise_error: bool = False) -> None:
        super().__init__()
        self.frontal_logit = frontal_logit
        self.lateral_logit = lateral_logit
        self.raise_error = raise_error

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.raise_error:
            raise RuntimeError("Simulated verifier crash at /secret/internal/model.py")
        logits = torch.tensor([[self.frontal_logit, self.lateral_logit]], dtype=x.dtype, device=x.device)
        return logits.expand(x.shape[0], -1)


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_inf001_lazy_thread_safe_initialization_and_provenance(
    synthetic_image: Image.Image,
) -> None:
    cfg = EngineConfig(
        enable_pretrained_content_verifier=True,
        verifier_allow_weight_download=False,
        allow_uncertain_inputs=False,
    )
    assessor = ChestXRaySuitabilityAssessor(config=cfg)
    assert isinstance(assessor.content_verifier, TorchXRayVisionViewVerifier)
    verifier = assessor.content_verifier

    # Must be lazy on construction (no model loaded before verify() runs)
    assert verifier._model is None

    # Disabling verifier falls back cleanly to ConservativeUnverifiedChecker
    conservative = ChestXRaySuitabilityAssessor(
        config=EngineConfig(enable_pretrained_content_verifier=False)
    )
    assert isinstance(conservative.content_verifier, ConservativeUnverifiedChecker)

    # Multi-threaded concurrent assess() initializes exactly one shared CPU instance
    if not XINARIO_DEFAULT_WEIGHTS_PATH.is_file():
        verifier._model = _StubViewModel(2.0, 2.5)
        verifier._loaded_weights_source = "unit_test_stub"

    barrier = threading.Barrier(4)

    def _run(_i: int):
        barrier.wait(timeout=3.0)
        return assessor.assess(synthetic_image, config=cfg)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(4)))

    assert verifier._model is not None
    assert all(p.device.type == "cpu" for p in verifier._model.parameters()) or not list(verifier._model.parameters())
    assert all(r.verifier_license == "Apache-2.0" for r in results)
    assert all(r.verifier_model_version == TorchXRayVisionViewVerifier.model_version for r in results)
    assert all(r.verifier_weight_source is not None for r in results)
    assert all(r.verifier_scores is not None for r in results)


def test_inf001_acceptance_rejection_and_uncertain_decision_paths(
    synthetic_image: Image.Image,
) -> None:
    # 1. Strong Lateral logit -> REJECTED (even if allow_uncertain_inputs=True)
    cfg_lat = EngineConfig(
        allow_uncertain_inputs=True,
        verifier_lateral_rejection_threshold=0.90,
    )
    verifier_lat = TorchXRayVisionViewVerifier(config=cfg_lat)
    verifier_lat._model = _StubViewModel(frontal_logit=0.0, lateral_logit=5.0)  # P(Lateral) ~ 0.9933
    verifier_lat._loaded_weights_source = "stub"
    res_lat = ChestXRaySuitabilityAssessor(config=cfg_lat, content_verifier=verifier_lat).assess(
        synthetic_image,
        config=cfg_lat,
    )
    assert res_lat.outcome == SuitabilityOutcome.REJECTED
    assert res_lat.permitted_to_proceed is False
    assert res_lat.radiographic_verification_status == "REJECTED_NON_FRONTAL_OR_LATERAL_VIEW"
    assert res_lat.verifier_scores is not None
    assert res_lat.verifier_scores["uncalibrated_lateral_score"] >= 0.99

    # 2. High Frontal score with default verifier_allow_auto_accept=False -> UNCERTAIN (blocked by default)
    cfg_safe = EngineConfig(
        allow_uncertain_inputs=False,
        verifier_allow_auto_accept=False,
    )
    verifier_front = TorchXRayVisionViewVerifier(config=cfg_safe)
    verifier_front._model = _StubViewModel(frontal_logit=6.0, lateral_logit=0.0)  # P(Frontal) ~ 0.9975
    verifier_front._loaded_weights_source = "stub"
    res_safe = ChestXRaySuitabilityAssessor(config=cfg_safe, content_verifier=verifier_front).assess(
        synthetic_image,
        config=cfg_safe,
    )
    assert res_safe.outcome == SuitabilityOutcome.UNCERTAIN
    assert res_safe.permitted_to_proceed is False
    assert res_safe.radiographic_verification_status == "VIEW_CHECK_FRONTAL_CONSISTENT_IDENTITY_UNVERIFIED"

    # 3. Legacy auto-accept setting cannot certify radiograph identity.
    cfg_auto = EngineConfig(
        allow_uncertain_inputs=False,
        verifier_allow_auto_accept=True,
        verifier_frontal_acceptance_threshold=0.95,
    )
    res_accept = ChestXRaySuitabilityAssessor(config=cfg_auto, content_verifier=verifier_front).assess(
        synthetic_image,
        config=cfg_auto,
    )
    assert res_accept.outcome == SuitabilityOutcome.UNCERTAIN
    assert res_accept.permitted_to_proceed is False
    assert res_accept.radiographic_verification_status == "VIEW_CHECK_FRONTAL_CONSISTENT_IDENTITY_UNVERIFIED"

    verifier_mid = TorchXRayVisionViewVerifier(config=cfg_auto)
    verifier_mid._model = _StubViewModel(frontal_logit=1.0, lateral_logit=0.0)  # P(Frontal) ~ 0.7311 < 0.95
    verifier_mid._loaded_weights_source = "stub"
    res_below = ChestXRaySuitabilityAssessor(config=cfg_auto, content_verifier=verifier_mid).assess(
        synthetic_image,
        config=cfg_auto,
    )
    assert res_below.outcome == SuitabilityOutcome.UNCERTAIN
    assert res_below.permitted_to_proceed is False
    assert res_below.radiographic_verification_status == "VIEW_CHECK_FRONTAL_CONSISTENT_IDENTITY_UNVERIFIED"


def test_inf001_missing_weights_and_verifier_exceptions_fail_closed(
    tmp_path: Path,
    synthetic_image: Image.Image,
    synthetic_png_bytes: bytes,
) -> None:
    missing_path = tmp_path / "nonexistent_weights.pt"

    # Missing weights -> fail closed as UNCERTAIN (blocked under default server config)
    cfg_missing_strict = EngineConfig(
        verifier_weights_path=missing_path,
        verifier_allow_weight_download=False,
        verifier_allow_auto_accept=True,
        allow_uncertain_inputs=False,
    )
    assessor_missing = ChestXRaySuitabilityAssessor(config=cfg_missing_strict)
    res_missing = assessor_missing.assess(synthetic_image, config=cfg_missing_strict)
    assert res_missing.outcome == SuitabilityOutcome.UNCERTAIN
    assert res_missing.permitted_to_proceed is False
    assert res_missing.radiographic_verification_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED"

    # Verifier execution exception inside model forward -> fail closed as UNCERTAIN & path-sanitized
    cfg_err_strict = EngineConfig(allow_uncertain_inputs=False, verifier_allow_auto_accept=True)
    verifier_err = TorchXRayVisionViewVerifier(config=cfg_err_strict)
    verifier_err._model = _StubViewModel(0.0, 0.0, raise_error=True)
    verifier_err._loaded_weights_source = "stub"
    assessor_err = ChestXRaySuitabilityAssessor(config=cfg_err_strict, content_verifier=verifier_err)

    res_err = assessor_err.assess(synthetic_image, config=cfg_err_strict)
    assert res_err.outcome == SuitabilityOutcome.UNCERTAIN
    assert res_err.permitted_to_proceed is False
    assert res_err.radiographic_verification_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED"
    assert all("/secret/internal" not in r for r in res_err.reasons)

    # Missing verifier weights must block even trusted research calls.
    cfg_err_research = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
        verifier_weights_path=missing_path,
        verifier_allow_weight_download=False,
    )
    pipe_research = RadiLensPipeline(
        config=cfg_err_research,
        registry=ModelRegistry(config=cfg_err_research),
    )
    resp = pipe_research.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert resp.status == "failed"
    assert resp.predictions == {}
    assert resp.unvalidated_research_output is True
    assert resp.suitability is not None
    assert resp.suitability.radiographic_verification_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED"


def test_inf001_request_cannot_bypass_verifier_or_gating(
    tmp_path: Path,
    synthetic_image: Image.Image,
    synthetic_png_bytes: bytes,
) -> None:
    # Request schema strictly forbids verifier override fields
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"verifier_allow_auto_accept": True})
    with pytest.raises(ValidationError):
        AnalysisRequest.model_validate({"allow_uncertain_inputs": True})

    # Strong lateral rejection cannot be bypassed even by allow_uncertain_inputs=True + is_synthetic_test_input=True
    cfg_research = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
    )
    verifier_lat = TorchXRayVisionViewVerifier(config=cfg_research)
    verifier_lat._model = _StubViewModel(frontal_logit=-2.0, lateral_logit=6.0)
    verifier_lat._loaded_weights_source = "stub"

    pipeline = RadiLensPipeline(
        config=cfg_research,
        registry=ModelRegistry(config=cfg_research),
        suitability_assessor=ChestXRaySuitabilityAssessor(
            config=cfg_research,
            content_verifier=verifier_lat,
        ),
    )
    blocked_lat = pipeline.analyze(
        _to_png_bytes(synthetic_image),
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert blocked_lat.status == "failed"
    assert blocked_lat.predictions == {}
    assert blocked_lat.suitability is not None
    assert blocked_lat.suitability.outcome == SuitabilityOutcome.REJECTED

    # Default strict config blocks UNCERTAIN frontal-consistent images despite is_synthetic_test_input=True
    cfg_strict = EngineConfig(
        outputs_dir=tmp_path / "outputs_strict",
        allow_uncertain_inputs=False,
        verifier_allow_auto_accept=False,
    )
    verifier_front = TorchXRayVisionViewVerifier(config=cfg_strict)
    verifier_front._model = _StubViewModel(frontal_logit=6.0, lateral_logit=0.0)
    verifier_front._loaded_weights_source = "stub"
    strict_pipe = RadiLensPipeline(
        config=cfg_strict,
        registry=ModelRegistry(config=cfg_strict),
        suitability_assessor=ChestXRaySuitabilityAssessor(
            config=cfg_strict,
            content_verifier=verifier_front,
        ),
    )
    blocked_uncertain = strict_pipe.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert blocked_uncertain.status == "failed"
    assert blocked_uncertain.predictions == {}
    assert blocked_uncertain.suitability is not None
    assert blocked_uncertain.suitability.outcome == SuitabilityOutcome.UNCERTAIN
