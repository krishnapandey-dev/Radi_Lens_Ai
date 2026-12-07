"""Focused FastAPI tests for RadiLens Phase 3.2 SaaS Services & Phase 3.1 Defect Fixes."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import threading
import time
import zipfile

from fastapi.testclient import TestClient
from PIL import Image

from backend.api.config import ApiSettings
from backend.api.worker import InferenceWorker, QueuedInferenceTask, sanitize_public_analysis_response
from backend.api.storage import InMemoryStateStore
from backend.config import EngineConfig
from backend.main import create_app
from backend.ml.registry import DEFAULT_REGISTRATIONS
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResponse,
    AttributionCoverageProxyResult,
    ExplanationResult,
    MaskQualityIndicators,
    ModelComparison,
    ModelId,
    ModelPrediction,
    SegmentationResult,
    SeverityResult,
    SuitabilityOutcome,
    SuitabilityResult,
    ValidationResult,
    XAITechnique,
)


def _png_bytes(width: int = 48, height: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(110, 120, 130)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeRegistry:
    supported_models = list(DEFAULT_REGISTRATIONS.keys())

    @staticmethod
    def get_registration(model_id: str):
        return DEFAULT_REGISTRATIONS[model_id]


class _SaaSTestPipeline:
    """Lightweight injected pipeline with controllable blocking and path-bearing outputs."""

    def __init__(self, config: EngineConfig, *, gate: threading.Event | None = None) -> None:
        self.config = config
        self.registry = _FakeRegistry()
        self.gate = gate
        self.calls: list[dict] = []

    def analyze(self, image_source, request=None, *, trusted_reviewed_input: bool = False):
        if self.gate is not None:
            self.gate.wait(timeout=5.0)

        source_is_bytes = isinstance(image_source, (bytes, bytearray))
        digest = hashlib.sha256(bytes(image_source)).hexdigest() if source_is_bytes else None
        self.calls.append({"is_bytes": source_is_bytes, "sha256": digest, "trusted": trusted_reviewed_input})

        req = request if isinstance(request, AnalysisRequest) else AnalysisRequest.model_validate(request or {})
        req_id = f"saas{len(self.calls):04d}"

        seg_dir = Path(self.config.outputs_dir) / "segmentation"
        xai_dir = Path(self.config.outputs_dir) / "xai"
        seg_dir.mkdir(parents=True, exist_ok=True)
        xai_dir.mkdir(parents=True, exist_ok=True)

        p_png = _png_bytes(32, 32)
        seg_over = seg_dir / f"{req_id}_overlay.png"
        xai_heat = xai_dir / f"{req_id}_densenet121_gradcam_heatmap.png"
        xai_over = xai_dir / f"{req_id}_densenet121_gradcam_overlay.png"
        if req.save_artifacts:
            seg_over.write_bytes(p_png)
            xai_heat.write_bytes(p_png)
            xai_over.write_bytes(p_png)

        is_comp = req.mode == AnalysisMode.COMPARATIVE
        preds = {
            "densenet121": ModelPrediction(
                model_id=ModelId.DENSENET121,
                architecture="DenseNet121",
                status="success",
                normal_probability=0.22,
                pneumonia_probability=0.78,
                predicted_class="PNEUMONIA",
                confidence=0.78,
                applied_threshold=0.40,
                threshold_source="checkpoint_metadata",
                latency_ms=42.0,
            )
        }
        if is_comp:
            preds["resnet18"] = ModelPrediction(
                model_id=ModelId.RESNET18,
                architecture="ResNet18",
                status="success",
                normal_probability=0.62,
                pneumonia_probability=0.38,
                predicted_class="NORMAL",
                confidence=0.62,
                applied_threshold=0.50,
                threshold_source="provisional_default",
                latency_ms=30.0,
            )

        return AnalysisResponse(
            request_id=req_id,
            mode=req.mode,
            status="success",
            device_used="cpu",
            validation=ValidationResult(valid=True, detected_format="PNG", encoded_width=48, encoded_height=48),
            suitability=SuitabilityResult(
                outcome=SuitabilityOutcome.ACCEPTED,
                permitted_to_proceed=True,
                assessment_method="test_verifier",
                reasons=["Test screening passed."],
            ),
            segmentation=SegmentationResult(
                status="success",
                original_size=(48, 48),
                combined_mask_path=str(seg_dir / f"{req_id}_combined_mask.png"),
                overlay_path=str(seg_over),
                quality=MaskQualityIndicators(
                    dimensions_valid=True,
                    values_finite=True,
                    binary_valid=True,
                    non_empty=True,
                    left_lung_present=True,
                    right_lung_present=True,
                    left_lung_coverage=0.19,
                    right_lung_coverage=0.21,
                    combined_lung_coverage=0.40,
                    lung_overlap_ratio=0.02,
                    plausible_coverage=True,
                    plausible_geometry=True,
                ),
            ),
            predictions=preds,
            comparison=ModelComparison(
                models_requested=["densenet121", "resnet18"],
                successful_models=["densenet121", "resnet18"],
                unanimous_agreement=False,
                consensus_prediction="SPLIT",
                vote_counts={"PNEUMONIA": 1, "NORMAL": 1},
                pneumonia_probability_min=0.38,
                pneumonia_probability_max=0.78,
                disagreement_summary="DenseNet121=PNEUMONIA vs ResNet18=NORMAL",
            )
            if is_comp
            else None,
            explanations=[
                ExplanationResult(
                    model_id=ModelId.DENSENET121,
                    technique=XAITechnique.GRADCAM,
                    status="success",
                    explained_target_class="PNEUMONIA",
                    target_class_index=1,
                    heatmap_shape=(224, 224),
                    min_score=0.0,
                    max_score=0.95,
                    mean_abs_score=0.21,
                    heatmap_path=str(xai_heat),
                    overlay_path=str(xai_over),
                    raw_artifact_path="/secret/raw.npz",
                    artifact_uri="file:///secret/raw.npz",
                )
            ],
            severity=SeverityResult(
                status="success",
                methodology="experimental_attribution_coverage_proxy",
                attribution_proxy=AttributionCoverageProxyResult(
                    model_id="densenet121",
                    technique=XAITechnique.GRADCAM,
                    target_class="PNEUMONIA",
                    normalization="minmax_abs",
                    threshold=0.5,
                    attribution_lung_coverage_fraction=0.184,
                ),
            ),
            operations_summary={"requested": ["all"], "executed": ["all"], "skipped": [], "failed": []},
            total_latency_ms=88.5,
        )


def _setup(tmp_path: Path, *, max_queued: int = 4, gate: threading.Event | None = None):
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    settings = ApiSettings(
        auth_mode="local_dev",
        enable_local_operator_mode=True,
        operator_token="phase32-secret",
        storage_provider="local",
        uploads_dir=tmp_path / "outputs" / "private_uploads",
        reports_dir=tmp_path / "outputs" / "private_reports",
        max_queued_jobs=max_queued,
    )
    pipeline = _SaaSTestPipeline(cfg, gate=gate)
    app = create_app(pipeline=pipeline, api_settings=settings, engine_config=cfg)
    return app, pipeline, settings


def _upload_and_approve(client: TestClient, headers: dict[str, str]):
    raw = _png_bytes()
    up = client.post("/api/v1/uploads", headers=headers, files={"file": ("cxr.png", raw, "image/png")})
    assert up.status_code == 201
    u = up.json()
    rev = client.post(
        f"/api/v1/operator/uploads/{u['upload_id']}/review",
        headers=headers,
        json={"decision": "approved", "expected_sha256": u["sha256"], "note": "Approved"},
    )
    assert rev.status_code == 200
    return u, raw


def _wait_job(client: TestClient, analysis_id: str, headers: dict[str, str]):
    for _ in range(100):
        resp = client.get(f"/api/v1/analyses/{analysis_id}", headers=headers).json()
        if resp["job_status"] in {"completed", "partial_success", "failed"}:
            return resp
        time.sleep(0.02)
    raise AssertionError("Job timed out")


def test_phase31_fixes_sanitization_verified_bytes_and_full_queue_shutdown(tmp_path: Path):
    gate = threading.Event()
    app, pipeline, settings = _setup(tmp_path, max_queued=1, gate=gate)
    headers = {"Authorization": "Bearer phase32-secret"}

    with TestClient(app) as client:
        u1, raw1 = _upload_and_approve(client, headers)

        # Submit job #1 (blocks inside worker on `gate`)
        r1 = client.post("/api/v1/analyses", headers=headers, json={"upload_id": u1["upload_id"], "mode": "quick", "primary_model_id": "densenet121", "explanations": ["gradcam"]})
        assert r1.status_code == 202
        id1 = r1.json()["analysis_id"]
        time.sleep(0.05)

        # Submit job #2 (fills the 1-slot queue)
        r2 = client.post("/api/v1/analyses", headers=headers, json={"upload_id": u1["upload_id"], "mode": "quick", "primary_model_id": "densenet121"})
        assert r2.status_code == 202
        id2 = r2.json()["analysis_id"]

        # Submit job #3 -> queue is full -> 429, MUST NOT leave phantom job record in history
        r3 = client.post("/api/v1/analyses", headers=headers, json={"upload_id": u1["upload_id"], "mode": "quick", "primary_model_id": "densenet121"})
        assert r3.status_code == 429
        history = client.get("/api/v1/analyses", headers=headers).json()
        assert history["total"] == 2
        assert {item["analysis_id"] for item in history["items"]} == {id1, id2}

        # Release gate so #1 and #2 finish
        gate.set()
        done1 = _wait_job(client, id1, headers)
        done2 = _wait_job(client, id2, headers)
        assert done1["job_status"] == "completed"
        assert done2["job_status"] == "completed"

        # Fix #3: exact verified bytes were passed to RadiLensPipeline.analyze
        assert pipeline.calls[0]["is_bytes"] is True
        assert pipeline.calls[0]["sha256"] == hashlib.sha256(raw1).hexdigest()

        # Fix #1: internal paths and artifact_uri are sanitized out of public response
        res = done1["result"]
        assert res["segmentation"]["overlay_path"] is None
        assert res["segmentation"]["combined_mask_path"] is None
        assert res["explanations"][0]["heatmap_path"] is None
        assert res["explanations"][0]["overlay_path"] is None
        assert res["explanations"][0]["raw_artifact_path"] is None
        assert res["explanations"][0]["artifact_uri"] is None
        assert res["explanations"][0]["mean_abs_score"] == 0.21

    # Tamper check on stored bytes before worker runs
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    app2, pipeline2, settings2 = _setup(tmp_path / "tamper", max_queued=2)
    with TestClient(app2) as client2:
        u2, _ = _upload_and_approve(client2, headers)
        rec2 = app2.state.store.get_upload("local-operator", u2["upload_id"])
        app2.state.storage.put_bytes(str(rec2.stored_path), b"corrupted-tampered-bytes", content_type="image/png")
        sub = client2.post("/api/v1/analyses", headers=headers, json={"upload_id": u2["upload_id"], "mode": "quick", "primary_model_id": "densenet121"}).json()
        failed_job = _wait_job(client2, sub["analysis_id"], headers)
        assert failed_job["job_status"] == "failed"
        assert len(pipeline2.calls) == 0  # Inference was NEVER called on tampered bytes

    # Fix #2: full-queue shutdown does not deadlock
    gate_full = threading.Event()
    store = InMemoryStateStore()
    worker = InferenceWorker(
        pipeline=_SaaSTestPipeline(cfg, gate=gate_full),
        store=store,
        storage=app2.state.storage,
        quota=app2.state.quota,
        settings=ApiSettings(operator_token="t", storage_provider="local", uploads_dir=tmp_path / "u3", reports_dir=tmp_path / "r3", max_queued_jobs=1),
    )
    worker.submit(QueuedInferenceTask(analysis_id="q1", user_id="local-operator", upload_id="u1", request=AnalysisRequest(mode=AnalysisMode.QUICK)))
    t_start = time.monotonic()
    gate_full.set()
    worker.shutdown(wait=True)
    assert time.monotonic() - t_start < 2.0
    assert not worker.is_alive


def test_patients_linked_analyses_history_and_reports(tmp_path: Path):
    app, _, _ = _setup(tmp_path)
    headers = {"Authorization": "Bearer phase32-secret"}

    with TestClient(app) as client:
        # Unauthorized checks
        assert client.get("/api/v1/patients").status_code == 401
        assert client.get("/api/v1/dashboard").status_code == 401
        assert client.get("/api/v1/reports").status_code == 401

        # Empty dashboard & analytics states
        empty_dash = client.get("/api/v1/dashboard", headers=headers).json()
        assert empty_dash["empty"] is True
        assert empty_dash["total_patients"] == 0
        empty_ana = client.get("/api/v1/analytics", headers=headers).json()
        assert empty_ana["empty"] is True
        assert empty_ana["evaluation_metrics_available"] is False

        # Create patient + reject duplicate
        p_resp = client.post(
            "/api/v1/patients",
            headers=headers,
            json={"patient_id": "PT-0510", "age_band": "50-59", "sex": "F", "cohort": "Eval-A", "notes": "Baseline"},
        )
        assert p_resp.status_code == 201
        assert p_resp.json()["analysis_count"] == 0

        dup = client.post("/api/v1/patients", headers=headers, json={"patient_id": "PT-0510"})
        assert dup.status_code == 409

        # Upload & run comparative linked analysis
        u, _ = _upload_and_approve(client, headers)
        sub = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={
                "upload_id": u["upload_id"],
                "patient_id": "PT-0510",
                "mode": "comparative",
                "model_ids": ["densenet121", "resnet18"],
                "primary_model_id": "densenet121",
                "explanations": ["gradcam"],
                "compute_attribution_proxy": True,
            },
        )
        assert sub.status_code == 202
        anl_id = sub.json()["analysis_id"]
        done = _wait_job(client, anl_id, headers)
        assert done["job_status"] == "completed"
        assert done["patient_id"] == "PT-0510"
        assert done["request_config"]["mode"] == "comparative"

        # Derived patient count & history
        p_get = client.get("/api/v1/patients/PT-0510", headers=headers).json()
        assert p_get["analysis_count"] == 1
        p_hist = client.get("/api/v1/patients/PT-0510/analyses", headers=headers).json()
        assert p_hist["total"] == 1

        # Safe deletion conflict while linked
        del_conflict = client.delete("/api/v1/patients/PT-0510", headers=headers)
        assert del_conflict.status_code == 409

        # Archive & verify archived patients cannot accept new analyses, then restore
        arch = client.patch("/api/v1/patients/PT-0510", headers=headers, json={"status": "Archived"})
        assert arch.status_code == 200 and arch.json()["status"] == "Archived"
        blocked_arch = client.post("/api/v1/analyses", headers=headers, json={"upload_id": u["upload_id"], "patient_id": "PT-0510", "mode": "quick"})
        assert blocked_arch.status_code == 409
        restored = client.patch("/api/v1/patients/PT-0510", headers=headers, json={"status": "Active"})
        assert restored.status_code == 200 and restored.json()["status"] == "Active"

        # Unlinked patient can be safely deleted
        client.post("/api/v1/patients", headers=headers, json={"patient_id": "PT-0599"})
        assert client.delete("/api/v1/patients/PT-0599", headers=headers).status_code == 204

        # Analysis history filtering
        filtered = client.get("/api/v1/analyses?mode=comparative&linkage=linked&predicted_class=PNEUMONIA", headers=headers).json()
        assert filtered["total"] == 1

        # Real PDF Report generation, reuse, PDF binary retrieval, retry, delete
        rep = client.post("/api/v1/reports", headers=headers, json={"analysis_id": anl_id})
        assert rep.status_code == 201
        rep_id = rep.json()["report_id"]

        reused = client.post("/api/v1/reports", headers=headers, json={"analysis_id": anl_id})
        assert reused.json()["report_id"] == rep_id

        pdf_resp = client.get(rep.json()["pdf_url"], headers=headers)
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert pdf_resp.content.startswith(b"%PDF-")

        retried = client.post(f"/api/v1/reports/{rep_id}/retry", headers=headers)
        assert retried.status_code == 200 and retried.json()["status"] == "ready"

        # Dashboard & Analytics calculations
        dash = client.get("/api/v1/dashboard", headers=headers).json()
        assert dash["total_patients"] == 1
        assert dash["total_analyses"] == 1
        assert dash["completed_analyses"] == 1
        assert dash["reports_generated"] == 1

        ana = client.get("/api/v1/analytics", headers=headers).json()
        assert ana["total_analyses"] == 1
        assert ana["agreement_rate_pct"] == 0.0  # Split vote -> 0% unanimous
        assert ana["xai_success_rate_pct"] == 100.0
        assert ana["evaluation_metrics_available"] is False

        # Delete report cleans up
        assert client.delete(f"/api/v1/reports/{rep_id}", headers=headers).status_code == 204
        assert client.get(f"/api/v1/reports/{rep_id}", headers=headers).status_code == 404


def test_notifications_settings_storage_and_export(tmp_path: Path):
    app, _, _ = _setup(tmp_path)
    headers = {"Authorization": "Bearer phase32-secret"}

    with TestClient(app) as client:
        # Incompatible settings defaults rejected (422)
        bad_set = client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"default_mode": "quick", "default_xai": "lime"},
        )
        assert bad_set.status_code == 422

        ok_set = client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"default_mode": "detailed", "default_xai": "lime", "display_name": "Dr. Test"},
        )
        assert ok_set.status_code == 200
        assert ok_set.json()["display_name"] == "Dr. Test"

        # Trigger notifications via patient create + analysis + report
        client.post("/api/v1/patients", headers=headers, json={"patient_id": "PT-0601"})
        u, _ = _upload_and_approve(client, headers)
        sub = client.post(
            "/api/v1/analyses",
            headers=headers,
            json={"upload_id": u["upload_id"], "patient_id": "PT-0601", "mode": "quick", "primary_model_id": "densenet121"},
        ).json()
        _wait_job(client, sub["analysis_id"], headers)

        notifs = client.get("/api/v1/notifications", headers=headers).json()
        assert notifs["total"] >= 2
        assert notifs["unread_count"] >= 2
        first_id = notifs["items"][0]["notification_id"]
        assert client.patch(f"/api/v1/notifications/{first_id}", headers=headers, json={"read": True}).json()["read"] is True
        assert client.post("/api/v1/notifications/read-all", headers=headers).status_code == 200
        assert client.get("/api/v1/notifications", headers=headers).json()["unread_count"] == 0

        # Activity, storage usage & protected ZIP export
        act = client.get("/api/v1/activity", headers=headers).json()
        assert act["total"] >= 3

        usage = client.get("/api/v1/storage/usage", headers=headers).json()
        assert usage["upload_files"] == 1
        assert usage["upload_bytes"] > 0

        exp = client.get("/api/v1/export", headers=headers)
        assert exp.status_code == 200
        assert exp.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
            names = zf.namelist()
            assert "research_records.json" in names
            assert not any(n.endswith(".pth") for n in names)
