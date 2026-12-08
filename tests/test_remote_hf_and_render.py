"""Tests for remote Hugging Face Space inference routing and Render lightweight startup."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.config import ApiSettings
from backend.api.object_storage import LocalObjectStorage
from backend.api.remote_inference import RemoteHuggingFacePipeline
from backend.api.storage import InMemoryStateStore
from backend.config import EngineConfig
from backend.main import create_app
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


def _sample_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color=(120, 120, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sample_analysis_response(request_id: str, mode: AnalysisMode = AnalysisMode.QUICK) -> dict[str, Any]:
    resp = AnalysisResponse(
        request_id=request_id,
        status="success",
        mode=mode,
        device_used="cuda",
        total_latency_ms=250.0,
        validation=ValidationResult(
            valid=True,
            detected_format="PNG",
            encoded_width=64,
            encoded_height=64,
            original_width=64,
            original_height=64,
            color_mode="RGB",
            file_size_bytes=512,
        ),
        suitability=SuitabilityResult(
            outcome=SuitabilityOutcome.ACCEPTED,
            permitted_to_proceed=True,
            assessment_method="remote_hf_screening",
        ),
        predictions={
            "resnet18": ModelPrediction(
                model_id="resnet18",
                architecture="ResNet18",
                status="success",
                predicted_class="PNEUMONIA",
                pneumonia_probability=0.82,
                normal_probability=0.18,
                applied_threshold=0.5,
            )
        },
        explanations=[
            ExplanationResult(
                model_id="resnet18",
                technique=XAITechnique.GRADCAM,
                status="success",
                explained_target_class="PNEUMONIA",
                target_class_index=1,
                execution_time_ms=80.0,
            )
        ],
    )
    return resp.model_dump(mode="json")


class _MockGradioClient:
    def __init__(self, space_id: str, *, token: str | None = None) -> None:
        self.space_id = space_id
        self.token = token
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.validate_response: Any = {
            "accepted": True,
            "review_status": "auto_accepted",
            "user_message": "Automated chest X-ray screening passed.",
            "validation_source": "automatic_upload_screening",
            "method": "txrv_view_and_lung_segmentation",
            "policy_version": "v1_remote_hf",
        }
        self.analyze_response: Any = None

    def predict(self, *args: Any, api_name: str) -> Any:
        self.calls.append((api_name, args))
        if api_name == "/validate_image":
            return self.validate_response
        if api_name == "/analyze":
            if self.analyze_response is not None:
                return self.analyze_response
            png_b64 = base64.b64encode(_sample_png_bytes()).decode("ascii")
            req_id = "req_remote_001"
            return {
                "result": _sample_analysis_response(req_id),
                "artifacts": {
                    f"segmentation/{req_id}_combined_mask.png": png_b64,
                    f"xai/{req_id}_resnet18_gradcam_heatmap.png": png_b64,
                    f"xai/{req_id}_resnet18_gradcam_overlay.png": png_b64,
                },
            }
        raise ValueError(f"Unexpected api_name: {api_name}")


def test_remote_hf_app_imports_zero_torch_in_fresh_process() -> None:
    code = (
        "import sys; "
        "from backend.api.config import ApiSettings; "
        "from backend.main import create_app; "
        "app = create_app(api_settings=ApiSettings("
        "inference_mode='remote_hf', storage_provider='local', "
        "auth_mode='local_dev', enable_local_operator_mode=True, operator_token='test')); "
        "assert 'torch' not in sys.modules; "
        "assert 'torchvision' not in sys.modules; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_production_remote_hf_requires_hf_token() -> None:
    with pytest.raises(ValueError, match="HF_TOKEN is required"):
        ApiSettings(
            environment="production",
            auth_mode="supabase",
            enable_local_operator_mode=False,
            cors_origins=["https://radilens.pages.dev"],
            inference_mode="remote_hf",
            hf_token=None,
        )


def test_remote_validate_uploaded_image_accept_reject_and_fail_closed(tmp_path: Path) -> None:
    mock_client = _MockGradioClient("Krishnap07/radilens-inference", token="hf_test")
    pipe = RemoteHuggingFacePipeline(
        space_id="Krishnap07/radilens-inference",
        hf_token="hf_test",
        config=EngineConfig(outputs_dir=tmp_path),
        client_factory=lambda space_id, token=None: mock_client,
    )
    img = Image.new("RGB", (64, 64), color=(100, 100, 100))

    decision = pipe.validate_uploaded_image(img, sha256="deadbeef")
    assert decision.accepted is True
    assert decision.review_status == "auto_accepted"
    assert decision.validated_sha256 == "deadbeef"
    assert mock_client.calls[-1][0] == "/validate_image"

    mock_client.validate_response = {
        "accepted": False,
        "review_status": "rejected",
        "user_message": "Lateral view rejected.",
    }
    rejected = pipe.validate_uploaded_image(img, sha256="deadbeef")
    assert rejected.accepted is False
    assert rejected.review_status == "rejected"
    assert "Lateral view" in rejected.user_message

    def _failing_client(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("HF Space unavailable")

    failing_pipe = RemoteHuggingFacePipeline(
        space_id="Krishnap07/radilens-inference",
        hf_token="hf_test",
        config=EngineConfig(outputs_dir=tmp_path),
        client_factory=_failing_client,
    )
    err_decision = failing_pipe.validate_uploaded_image(img, sha256="deadbeef")
    assert err_decision.accepted is False
    assert err_decision.review_status == "rejected"


def test_remote_analyze_signs_approval_and_materializes_artifacts(tmp_path: Path) -> None:
    mock_client = _MockGradioClient("Krishnap07/radilens-inference", token="hf_test")
    png_b64 = base64.b64encode(_sample_png_bytes()).decode("ascii")
    req_id = "req_deep_001"
    mock_client.analyze_response = {
        "result": _sample_analysis_response(req_id, mode=AnalysisMode.DEEP),
        "artifacts": {
            f"segmentation/{req_id}_combined_mask.png": png_b64,
            f"xai/{req_id}_resnet18_gradcam_heatmap.png": png_b64,
            "../escape.png": png_b64,
        },
    }
    secret = "super-secret-signing-key"
    pipe = RemoteHuggingFacePipeline(
        space_id="Krishnap07/radilens-inference",
        hf_token="hf_test",
        config=EngineConfig(outputs_dir=tmp_path),
        review_signing_secret=secret,
        client_factory=lambda space_id, token=None: mock_client,
    )
    raw_bytes = _sample_png_bytes()
    req = AnalysisRequest(mode=AnalysisMode.DEEP)

    res = pipe.analyze(
        raw_bytes,
        req,
        trusted_reviewed_input=True,
        auto_validated_input=False,
    )
    assert res.request_id == req_id
    assert res.mode == AnalysisMode.DEEP

    api_name, args = mock_client.calls[-1]
    assert api_name == "/analyze"
    sent_b64, sent_options, sent_approval = args
    assert base64.b64decode(sent_b64) == raw_bytes
    assert sent_options["mode"] == "deep"
    assert sent_approval["review_status"] == "approved"
    assert sent_approval["sha256"] == hashlib.sha256(raw_bytes).hexdigest()

    # Verify HMAC signature
    sig = sent_approval.pop("signature")
    sent_approval.pop("signature_alg")
    canonical = json.dumps(sent_approval, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_sig = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    assert hmac.compare_digest(sig, expected_sig)

    assert (tmp_path / "segmentation" / f"{req_id}_combined_mask.png").is_file()
    assert (tmp_path / "xai" / f"{req_id}_resnet18_gradcam_heatmap.png").is_file()
    assert not (tmp_path.parent / "escape.png").exists()


def test_fastapi_end_to_end_with_remote_hf_pipeline(tmp_path: Path) -> None:
    mock_client = _MockGradioClient("Krishnap07/radilens-inference", token="hf_test")
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
    )
    remote_pipe = RemoteHuggingFacePipeline(
        space_id="Krishnap07/radilens-inference",
        hf_token="hf_test",
        config=cfg,
        client_factory=lambda space_id, token=None: mock_client,
    )
    settings = ApiSettings(
        environment="development",
        auth_mode="local_dev",
        enable_local_operator_mode=True,
        operator_token="op-secret-token",
        inference_mode="remote_hf",
        storage_provider="local",
        uploads_dir=tmp_path / "uploads",
        reports_dir=tmp_path / "reports",
    )
    app = create_app(
        pipeline=remote_pipe,
        store=InMemoryStateStore(),
        storage=LocalObjectStorage(tmp_path / "obj_storage"),
        api_settings=settings,
        engine_config=cfg,
    )
    headers = {"Authorization": "Bearer op-secret-token"}

    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["device"] == "remote_hf"
        assert health.json()["models_registered"] == 4

        models = client.get("/api/v1/models", headers=headers)
        assert models.status_code == 200
        assert len(models.json()) == 4
        assert all(m["checkpoint_available"] is True for m in models.json())

        raw_upload_bytes = _sample_png_bytes()
        expected_sha = hashlib.sha256(raw_upload_bytes).hexdigest()
        upload = client.post(
            "/api/v1/uploads",
            headers=headers,
            files={"file": ("cxr.png", raw_upload_bytes, "image/png")},
        )
        assert upload.status_code == 201
        upload_id = upload.json()["upload_id"]
        assert upload.json()["review_status"] == "auto_accepted"
        assert upload.json()["sha256"] == expected_sha
        assert upload.json()["reviewed_sha256"] == expected_sha
        assert mock_client.calls[0][0] == "/validate_image"
        assert base64.b64decode(mock_client.calls[0][1][0]) == raw_upload_bytes

        created = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={"upload_id": upload_id, "mode": "quick", "primary_model_id": "resnet18"},
        )
        assert created.status_code == 202
        analysis_id = created.json()["analysis_id"]

        for _ in range(40):
            job = client.get(f"/api/v1/analyses/{analysis_id}", headers=headers).json()
            if job["job_status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert job["job_status"] == "completed"
        assert job["result"]["predictions"]["resnet18"]["predicted_class"] == "PNEUMONIA"
        analyze_calls = [c for c in mock_client.calls if c[0] == "/analyze"]
        assert len(analyze_calls) == 1
        assert analyze_calls[0][1][2] is None


def test_remote_analyze_timeout_fails_first_job_and_allows_next_job(tmp_path: Path) -> None:
    class _FakeJob:
        def __init__(self, *, should_timeout: bool, payload: dict[str, Any] | None = None) -> None:
            self.should_timeout = should_timeout
            self.payload = payload
            self.cancelled = False
            self.seen_timeout: float | None = None

        def result(self, timeout: float | None = None) -> Any:
            self.seen_timeout = timeout
            if self.should_timeout:
                raise TimeoutError("simulated timeout")
            return self.payload

        def cancel(self) -> None:
            self.cancelled = True

    class _SubmitClient:
        def __init__(self) -> None:
            self.analyze_count = 0
            self.jobs: list[_FakeJob] = []

        def predict(self, *args: Any, api_name: str) -> Any:
            raise AssertionError("Expected submit() to be used instead of blocking predict()")

        def submit(self, *args: Any, api_name: str) -> _FakeJob:
            if api_name == "/validate_image":
                return _FakeJob(
                    should_timeout=False,
                    payload={
                        "accepted": True,
                        "review_status": "auto_accepted",
                        "validation_source": "auto_policy",
                        "method": "cxr_auto_validation_v1",
                        "policy_version": "2026-12-08.v1",
                    },
                )
            if api_name == "/analyze":
                self.analyze_count += 1
                if self.analyze_count == 1:
                    job = _FakeJob(should_timeout=True)
                else:
                    png_b64 = base64.b64encode(_sample_png_bytes()).decode("ascii")
                    req_id = "req_after_timeout"
                    job = _FakeJob(
                        should_timeout=False,
                        payload={
                            "result": _sample_analysis_response(req_id),
                            "artifacts": {f"segmentation/{req_id}_combined_mask.png": png_b64},
                        },
                    )
                self.jobs.append(job)
                return job
            raise ValueError(f"Unexpected api_name: {api_name}")

    submit_client = _SubmitClient()
    cfg = EngineConfig(outputs_dir=tmp_path / "outputs")
    remote_pipe = RemoteHuggingFacePipeline(
        space_id="Krishnap07/radilens-inference",
        hf_token="hf_test",
        config=cfg,
        timeout_seconds=12.0,
        client_factory=lambda space_id, token=None: submit_client,
    )
    settings = ApiSettings(
        environment="development",
        auth_mode="local_dev",
        enable_local_operator_mode=True,
        operator_token="op-secret-token",
        inference_mode="remote_hf",
        storage_provider="local",
        uploads_dir=tmp_path / "uploads",
        reports_dir=tmp_path / "reports",
    )
    app = create_app(
        pipeline=remote_pipe,
        store=InMemoryStateStore(),
        storage=LocalObjectStorage(tmp_path / "obj_storage"),
        api_settings=settings,
        engine_config=cfg,
    )
    headers = {"Authorization": "Bearer op-secret-token"}

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/uploads",
            headers=headers,
            files={"file": ("cxr.png", _sample_png_bytes(), "image/png")},
        )
        assert upload.status_code == 201
        upload_id = upload.json()["upload_id"]

        job1 = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={"upload_id": upload_id, "mode": "quick", "primary_model_id": "resnet18"},
        ).json()
        job2 = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={"upload_id": upload_id, "mode": "quick", "primary_model_id": "resnet18"},
        ).json()

        for _ in range(40):
            s1 = client.get(f"/api/v1/analyses/{job1['analysis_id']}", headers=headers).json()
            s2 = client.get(f"/api/v1/analyses/{job2['analysis_id']}", headers=headers).json()
            if s1["job_status"] in ("completed", "failed") and s2["job_status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert s1["job_status"] == "failed"
        assert "timed out" in (s1["error"] or "").lower()
        assert submit_client.jobs[0].cancelled is True
        assert submit_client.jobs[0].seen_timeout == 12.0
        assert s2["job_status"] == "completed"


def test_remote_http_pipeline_contract_validate_and_zip_analyze(tmp_path: Path) -> None:
    import zipfile
    import httpx
    from backend.api.remote_inference import RemoteHTTPPipeline

    raw_bytes = _sample_png_bytes()
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()
    req_id = "req_http_001"

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w") as zf:
        zf.writestr("analysis_response.json", json.dumps(_sample_analysis_response(req_id)))
        zf.writestr(f"segmentation/{req_id}_combined_mask.png", raw_bytes)
        zf.writestr(f"xai/{req_id}_resnet18_gradcam_heatmap.png", raw_bytes)
        zf.writestr("../unsafe.png", raw_bytes)
    zip_payload = zip_buf.getvalue()

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer http-secret"
        if request.url.path == "/validate_image":
            return httpx.Response(
                200,
                json={
                    "accepted": True,
                    "review_status": "auto_accepted",
                    "validated_sha256": expected_sha,
                    "validation_source": "auto_policy",
                    "method": "cxr_auto_validation_v1",
                    "policy_version": "2026-12-08.v1",
                    "user_message": "OK",
                },
            )
        if request.url.path == "/analyze":
            return httpx.Response(200, content=zip_payload, headers={"content-type": "application/zip"})
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    pipe = RemoteHTTPPipeline(
        base_url="https://inference.example.com",
        token="http-secret",
        config=EngineConfig(outputs_dir=tmp_path),
        http_client=mock_http,
    )

    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    decision = pipe.validate_uploaded_image(img, sha256=expected_sha, raw_bytes=raw_bytes)
    assert decision.accepted is True
    assert decision.validated_sha256 == expected_sha

    res = pipe.analyze(raw_bytes, AnalysisRequest(mode=AnalysisMode.QUICK), auto_validated_input=True)
    assert res.request_id == req_id
    assert (tmp_path / "segmentation" / f"{req_id}_combined_mask.png").is_file()
    assert (tmp_path / "xai" / f"{req_id}_resnet18_gradcam_heatmap.png").is_file()
    assert not (tmp_path.parent / "unsafe.png").exists()
