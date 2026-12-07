"""Focused FastAPI tests for RadiLens Phase 3.1 Core AI Backend."""

from __future__ import annotations

import io
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from backend.api.config import ApiSettings
from backend.config import EngineConfig
from backend.main import create_app
from backend.ml.registry import DEFAULT_REGISTRATIONS
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResponse,
    ExplanationResult,
    ModelId,
    ModelPrediction,
    SuitabilityOutcome,
    SuitabilityResult,
    ValidationResult,
    XAITechnique,
)


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeRegistry:
    supported_models = list(DEFAULT_REGISTRATIONS.keys())

    @staticmethod
    def get_registration(model_id: str):
        return DEFAULT_REGISTRATIONS[model_id]


class _FakePipeline:
    """Lightweight injected pipeline for API orchestration tests."""

    def __init__(self, config: EngineConfig, mode_behavior: str = "success") -> None:
        self.config = config
        self.registry = _FakeRegistry()
        self.mode_behavior = mode_behavior
        self.calls: list[dict] = []

    def analyze(self, image_source, request=None, *, trusted_reviewed_input: bool = False):
        self.calls.append({"image_source": image_source, "trusted_reviewed_input": trusted_reviewed_input})
        req = request if isinstance(request, AnalysisRequest) else AnalysisRequest.model_validate(request or {})
        req_id = "testreq001"

        if self.mode_behavior == "failed":
            return AnalysisResponse(
                request_id=req_id,
                mode=req.mode,
                status="failed",
                device_used="cpu",
                validation=ValidationResult(valid=True, detected_format="PNG", encoded_width=64, encoded_height=64),
                suitability=SuitabilityResult(
                    outcome=SuitabilityOutcome.REJECTED,
                    permitted_to_proceed=False,
                    assessment_method="fake_verifier",
                    reasons=["Rejected test input."],
                ),
                operations_summary={"requested": ["validation", "suitability"], "executed": ["validation", "suitability"], "skipped": [], "failed": ["suitability"]},
                total_latency_ms=12.0,
                errors=["Input rejected by suitability gate."],
            )

        if req.save_artifacts:
            xai_dir = Path(self.config.outputs_dir) / "xai"
            xai_dir.mkdir(parents=True, exist_ok=True)
            _png = _make_png_bytes(32, 32)
            (xai_dir / f"{req_id}_resnet18_gradcam_heatmap.png").write_bytes(_png)
            (xai_dir / f"{req_id}_resnet18_gradcam_overlay.png").write_bytes(_png)

        status = "partial_success" if self.mode_behavior == "partial_success" else "success"
        return AnalysisResponse(
            request_id=req_id,
            mode=req.mode,
            status=status,
            device_used="cpu",
            validation=ValidationResult(valid=True, detected_format="PNG", encoded_width=64, encoded_height=64),
            suitability=SuitabilityResult(
                outcome=SuitabilityOutcome.ACCEPTED,
                permitted_to_proceed=True,
                assessment_method="fake_verifier",
                reasons=["Accepted test input."],
            ),
            predictions={
                "resnet18": ModelPrediction(
                    model_id=ModelId.RESNET18,
                    architecture="ResNet18",
                    status="success",
                    normal_probability=0.8,
                    pneumonia_probability=0.2,
                    predicted_class="NORMAL",
                    confidence=0.8,
                    applied_threshold=0.5,
                    threshold_source="provisional_default",
                    latency_ms=10.0,
                )
            },
            explanations=[
                ExplanationResult(
                    model_id=ModelId.RESNET18,
                    technique=XAITechnique.GRADCAM,
                    status="success",
                    explained_target_class="NORMAL",
                    target_class_index=0,
                    attribution_type="non_negative_activation",
                    heatmap_shape=(224, 224),
                    min_score=0.0,
                    max_score=0.9,
                    mean_abs_score=0.2,
                )
            ],
            operations_summary={"requested": ["validation", "classification"], "executed": ["validation", "classification"], "skipped": [], "failed": []},
            total_latency_ms=25.0,
            warnings=["Simulated partial warning."] if status == "partial_success" else [],
        )


def _build_client(tmp_path: Path, *, max_bytes: int = 25 * 1024 * 1024, behavior: str = "success"):
    cfg = EngineConfig(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        max_image_bytes=max_bytes,
    )
    settings = ApiSettings(
        auth_mode="local_dev",
        enable_local_operator_mode=True,
        operator_token="test-operator-secret",
        storage_provider="local",
        uploads_dir=tmp_path / "private_uploads",
        max_queued_jobs=2,
    )
    pipeline = _FakePipeline(cfg, mode_behavior=behavior)
    app = create_app(pipeline=pipeline, api_settings=settings, engine_config=cfg)
    return app, pipeline


def _poll_until_done(client: TestClient, analysis_id: str, headers: dict[str, str]):
    for _ in range(50):
        resp = client.get(f"/api/v1/analyses/{analysis_id}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        if data["job_status"] in {"completed", "partial_success", "failed"}:
            return data
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for analysis job completion.")


def test_health_models_and_capabilities(tmp_path: Path):
    app, _ = _build_client(tmp_path)
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["models_registered"] == 4

        models = client.get("/api/v1/models")
        assert models.status_code == 200
        assert len(models.json()) == 4

        one = client.get("/api/v1/models/densenet121")
        assert one.status_code == 200
        assert one.json()["default_threshold"] == 0.40

        missing = client.get("/api/v1/models/unknown_model")
        assert missing.status_code == 404

        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        assert caps.json()["limits"]["max_image_bytes"] == 25 * 1024 * 1024


def test_upload_validation_and_size_limit(tmp_path: Path):
    app, _ = _build_client(tmp_path, max_bytes=200)
    headers = {"Authorization": "Bearer test-operator-secret"}
    with TestClient(app) as client:
        # Unauthorized upload fails closed
        unauth = client.post("/api/v1/uploads", files={"file": ("x.png", b"abc", "image/png")})
        assert unauth.status_code == 401

        # Invalid image bytes rejected (422)
        bad = client.post(
            "/api/v1/uploads",
            headers=headers,
            files={"file": ("bad.txt", b"not-an-image", "text/plain")},
        )
        assert bad.status_code == 422

        # Oversized payload rejected during streaming read (413)
        big = client.post(
            "/api/v1/uploads",
            headers=headers,
            files={"file": ("big.png", b"A" * 250, "image/png")},
        )
        assert big.status_code == 413


def test_unreviewed_rejection_and_client_override_rejection(tmp_path: Path):
    app, _ = _build_client(tmp_path)
    headers = {"Authorization": "Bearer test-operator-secret"}
    png = _make_png_bytes()

    with TestClient(app) as client:
        up = client.post(
            "/api/v1/uploads",
            headers=headers,
            files={"file": ("cxr.png", png, "image/png")},
        )
        assert up.status_code == 201
        upload_id = up.json()["upload_id"]
        assert up.json()["review_status"] == "pending_review"

        # Unreviewed upload cannot proceed (403)
        blocked = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={"upload_id": upload_id, "mode": "quick"},
        )
        assert blocked.status_code == 403

        # Client-controlled trust/preprocessing overrides rejected (422)
        for forbidden_key, val in [
            ("trusted_reviewed_input", True),
            ("is_synthetic_test_input", True),
            ("preprocessing_override", {}),
        ]:
            bad_req = client.post(
                "/api/v1/analyses",
                headers=headers,
                json={"upload_id": upload_id, "mode": "quick", forbidden_key: val},
            )
            assert bad_req.status_code == 422

        # Digest mismatch on review rejected (409)
        mismatch = client.post(
            f"/api/v1/operator/uploads/{upload_id}/review",
            headers=headers,
            json={"decision": "approved", "expected_sha256": "0" * 64},
        )
        assert mismatch.status_code == 409


def test_analysis_lifecycle_artifacts_and_traversal_guard(tmp_path: Path):
    app, pipeline = _build_client(tmp_path, behavior="success")
    headers = {"Authorization": "Bearer test-operator-secret"}
    png = _make_png_bytes()

    with TestClient(app) as client:
        up = client.post(
            "/api/v1/uploads",
            headers=headers,
            files={"file": ("cxr.png", png, "image/png")},
        )
        upload_id = up.json()["upload_id"]
        sha = up.json()["sha256"]

        # Protected image retrieval
        img_resp = client.get(f"/api/v1/uploads/{upload_id}/image", headers=headers)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")

        # Operator approval bound to exact digest
        rev = client.post(
            f"/api/v1/operator/uploads/{upload_id}/review",
            headers=headers,
            json={"decision": "approved", "expected_sha256": sha, "note": "Verified frontal CXR"},
        )
        assert rev.status_code == 200
        assert rev.json()["review_status"] == "approved"

        # Submit quick analysis
        sub = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={
                "upload_id": upload_id,
                "mode": "quick",
                "primary_model_id": "resnet18",
                "explanations": ["gradcam"],
                "run_segmentation": False,
                "save_artifacts": True,
            },
        )
        assert sub.status_code == 202
        analysis_id = sub.json()["analysis_id"]

        done = _poll_until_done(client, analysis_id, headers)
        assert done["job_status"] == "completed"
        assert done["result"]["status"] == "success"
        assert pipeline.calls[0]["trusted_reviewed_input"] is True

        # Artifacts manifest & protected retrieval
        manifest = client.get(f"/api/v1/analyses/{analysis_id}/artifacts", headers=headers)
        assert manifest.status_code == 200
        items = manifest.json()["artifacts"]
        assert len(items) >= 3  # normalized + heatmap + overlay

        first_art = items[0]
        art_resp = client.get(first_art["url"], headers=headers)
        assert art_resp.status_code == 200

        # Unauthorized & missing & traversal artifact requests
        assert client.get(first_art["url"]).status_code == 401
        assert client.get(f"/api/v1/analyses/{analysis_id}/artifacts/missing_id", headers=headers).status_code == 404
        assert client.get(f"/api/v1/analyses/{analysis_id}/artifacts/..%2F..%2Fsecret", headers=headers).status_code == 404


def test_partial_and_failed_job_serialization(tmp_path: Path):
    for behavior, expected_job_status in [("partial_success", "partial_success"), ("failed", "failed")]:
        sub_dir = tmp_path / behavior
        app, _ = _build_client(sub_dir, behavior=behavior)
        headers = {"Authorization": "Bearer test-operator-secret"}
        with TestClient(app) as client:
            up = client.post(
                "/api/v1/uploads",
                headers=headers,
                files={"file": ("cxr.png", _make_png_bytes(), "image/png")},
            ).json()
            client.post(
                f"/api/v1/operator/uploads/{up['upload_id']}/review",
                headers=headers,
                json={"decision": "approved", "expected_sha256": up["sha256"]},
            )
            sub = client.post(
                "/api/v1/analyses",
                headers=headers,
                json={"upload_id": up["upload_id"], "mode": "quick", "run_segmentation": False, "save_artifacts": False},
            ).json()
            done = _poll_until_done(client, sub["analysis_id"], headers)
            assert done["job_status"] == expected_job_status
            assert done["result"]["status"] == ("partial_success" if behavior == "partial_success" else "failed")
