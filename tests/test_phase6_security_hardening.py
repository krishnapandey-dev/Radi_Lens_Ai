"""Phase 6 focused security hardening and two-user isolation tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import uuid
import zipfile

from dotenv import load_dotenv
from fastapi.testclient import TestClient
import jwt
from PIL import Image
import pytest

from backend.api.config import ApiSettings
from backend.api.object_storage import LocalObjectStorage
from backend.api.postgres_store import PostgresStateStore
from backend.api.schemas import AnalysisJobResponse, PatientCreateRequest
from backend.api.storage import InMemoryStateStore, StoredUploadRecord
from backend.config import EngineConfig
from backend.main import create_app
from tests.test_api_v1 import _FakePipeline


def _make_jwt(
    sub: str,
    email: str,
    secret: str,
    *,
    exp_delta_seconds: int = 3600,
    issuer: str = "https://test.supabase.co/auth/v1",
    audience: str = "authenticated",
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "email": email,
        "iss": issuer,
        "aud": audience,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=exp_delta_seconds)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("L", (64, 64), color=128).save(buf, format="PNG")
    return buf.getvalue()


def test_production_config_guards_and_security_headers(tmp_path: Path):
    # Production must refuse local_dev / local operator mode and wildcard CORS
    with pytest.raises(ValueError):
        ApiSettings(
            environment="production",
            auth_mode="local_dev",
            enable_local_operator_mode=True,
            storage_provider="local",
        )
    with pytest.raises(ValueError):
        ApiSettings(
            environment="production",
            auth_mode="supabase",
            cors_origins=("*",),
            storage_provider="local",
        )

    secret = "phase6-test-jwt-secret-key-32bytes!!"
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    settings = ApiSettings(
        environment="production",
        auth_mode="supabase",
        supabase_url="https://test.supabase.co",
        supabase_jwt_secret=secret,
        cors_origins=("https://radilens.example.com",),
        storage_provider="local",
        uploads_dir=tmp_path / "uploads",
        rate_limit_anon_per_min=5,
        rate_limit_auth_per_min=50,
    )
    app = create_app(
        engine_config=cfg,
        api_settings=settings,
        pipeline=_FakePipeline(cfg),
        store=InMemoryStateStore(),
        storage=LocalObjectStorage(tmp_path / "objects"),
    )
    tok = _make_jwt("user-a", "a@example.com", secret)
    with TestClient(app) as client:
        # Docs disabled in production
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # Health endpoint exposes security headers
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.headers["x-content-type-options"] == "nosniff"
        assert h.headers["x-frame-options"] == "DENY"
        assert "strict-transport-security" in h.headers

        # Operator cross-user review disabled in production
        rev = client.get("/api/v1/operator/uploads/pending", headers={"Authorization": f"Bearer {tok}"})
        assert rev.status_code == 403

        # Rate limiter triggers 429 on repeated unauthenticated calls
        for _ in range(5):
            client.get("/api/v1/models")
        limited = client.get("/api/v1/models")
        assert limited.status_code == 429
        assert "retry-after" in limited.headers


def test_two_user_isolation_jwt_and_no_store_headers(tmp_path: Path):
    secret = "phase6-test-jwt-secret-key-32bytes!!"
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    settings = ApiSettings(
        environment="development",
        auth_mode="supabase",
        supabase_url="https://test.supabase.co",
        supabase_jwt_secret=secret,
        storage_provider="local",
        uploads_dir=tmp_path / "uploads",
        enable_rate_limit=False,
    )
    store = InMemoryStateStore()
    storage = LocalObjectStorage(tmp_path / "objects")
    app = create_app(
        engine_config=cfg,
        api_settings=settings,
        pipeline=_FakePipeline(cfg),
        store=store,
        storage=storage,
    )

    tok_a = _make_jwt("user-alice", "alice@example.com", secret)
    tok_b = _make_jwt("user-bob", "bob@example.com", secret)
    expired = _make_jwt("user-alice", "alice@example.com", secret, exp_delta_seconds=-60)
    tampered = tok_a[:-4] + "XXXX"

    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    with TestClient(app) as client:
        # 1. Unauthenticated, expired, tampered rejected
        for ep in [
            ("GET", "/api/v1/auth/me"),
            ("GET", "/api/v1/patients"),
            ("GET", "/api/v1/analyses"),
            ("GET", "/api/v1/reports"),
            ("GET", "/api/v1/notifications"),
            ("GET", "/api/v1/settings"),
            ("GET", "/api/v1/export"),
        ]:
            assert client.request(ep[0], ep[1]).status_code == 401
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401

        # 2. Ordinary user cannot self-elevate
        onb = client.post(
            "/api/v1/auth/onboarding",
            headers=hdr_a,
            json={"display_name": "Alice", "institution": "General", "research_role": "Doctor"},
        )
        assert onb.status_code == 200
        assert onb.json()["is_reviewer"] is False
        assert client.get("/api/v1/operator/uploads/pending", headers=hdr_a).status_code == 403

        # 3. User B creates fictional patient, upload, analysis, and report
        p_b = client.post(
            "/api/v1/patients",
            headers=hdr_b,
            json={"full_name": "Vikram Mehta", "age_years": 54, "gender": "Male", "age_band": "54 yrs", "sex": "M"},
        )
        assert p_b.status_code == 201
        pid_b = p_b.json()["patient_id"]

        up_b = client.post(
            "/api/v1/uploads",
            headers=hdr_b,
            files={"file": ("bob_cxr.png", _png_bytes(), "image/png")},
        )
        assert up_b.status_code == 201
        uid_b = up_b.json()["upload_id"]
        sha_b = up_b.json()["sha256"]

        # Mark Bob's upload auto_accepted for test submission
        rec_b = store.get_upload("user-bob", uid_b)
        assert rec_b is not None
        rec_b.review_status = "auto_accepted"
        rec_b.reviewed_sha256 = sha_b
        rec_b.validation_source = "auto_policy"
        rec_b.validation_method = "cxr_auto_validation_v1"
        rec_b.validation_policy_version = "2026-12-08.v1"

        # User B image download has Cache-Control: no-store
        img_b = client.get(f"/api/v1/uploads/{uid_b}/image", headers=hdr_b)
        assert img_b.status_code == 200
        assert "no-store" in img_b.headers.get("cache-control", "")

        # 4. User A cannot access, modify, or delete User B's patient, upload, or export
        assert client.get(f"/api/v1/patients/{pid_b}", headers=hdr_a).status_code == 404
        assert "no-store" in client.get("/api/v1/patients", headers=hdr_a).headers.get("cache-control", "")
        assert client.patch(f"/api/v1/patients/{pid_b}", headers=hdr_a, json={"notes": "hacked"}).status_code == 404
        assert client.delete(f"/api/v1/patients/{pid_b}", headers=hdr_a).status_code == 404
        assert client.get(f"/api/v1/uploads/{uid_b}", headers=hdr_a).status_code == 404
        assert client.get(f"/api/v1/uploads/{uid_b}/image", headers=hdr_a).status_code == 404
        assert client.delete(f"/api/v1/uploads/{uid_b}", headers=hdr_a).status_code == 404
        assert client.post("/api/v1/analyses", headers=hdr_a, json={"upload_id": uid_b, "mode": "quick"}).status_code == 404

        exp_a = client.get("/api/v1/export", headers=hdr_a)
        assert exp_a.status_code == 200
        assert "no-store" in exp_a.headers.get("cache-control", "")
        with zipfile.ZipFile(io.BytesIO(exp_a.content)) as zf:
            manifest_txt = zf.read("patients.json").decode("utf-8") if "patients.json" in zf.namelist() else ""
            assert pid_b not in manifest_txt
            assert "Vikram Mehta" not in manifest_txt


def test_supabase_rls_and_restart_persistence_verified():
    load_dotenv(".env")
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL not configured")

    store = PostgresStateStore(dsn)
    uid = f"phase6-persist-{uuid.uuid4().hex[:8]}"
    try:
        # 1. Verify RLS enabled on all 13 tables & anon has 0 privileges
        with store._pool.connection() as conn:
            rls_rows = conn.execute(
                """
                SELECT relname, relrowsecurity
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public' AND c.relkind = 'r'
                """
            ).fetchall()
            rls_map = {r["relname"]: r["relrowsecurity"] for r in rls_rows}
            for tbl in [
                "user_profiles", "user_preferences", "authorized_reviewers", "patients",
                "uploads", "image_reviews", "analysis_jobs", "analysis_results",
                "artifact_metadata", "pdf_reports", "notifications", "activity_history",
                "pending_object_deletions",
            ]:
                assert rls_map.get(tbl) is True, f"RLS not enabled on {tbl}"

            anon_privs = conn.execute(
                """
                SELECT table_name, privilege_type
                FROM information_schema.role_table_grants
                WHERE grantee = 'anon' AND table_schema = 'public'
                """
            ).fetchall()
            assert len(anon_privs) == 0, f"Unexpected anon grants: {anon_privs}"

            auth_writes = conn.execute(
                """
                SELECT table_name, privilege_type
                FROM information_schema.role_table_grants
                WHERE grantee = 'authenticated' AND table_schema = 'public'
                  AND privilege_type IN ('INSERT', 'UPDATE', 'DELETE')
                """
            ).fetchall()
            assert len(auth_writes) == 0, f"Unexpected authenticated write grants: {auth_writes}"

        # 2. Verify records survive store restart
        store.ensure_user_profile(user_id=uid, email=f"{uid}@example.com")
        p = store.create_patient(
            uid,
            PatientCreateRequest(full_name="Meera Iyer", age_years=38, gender="Female", age_band="38 yrs", sex="F"),
        )
        store.close()

        restarted = PostgresStateStore(dsn)
        try:
            fetched = restarted.get_patient(uid, p.patient_id)
            assert fetched is not None
            assert fetched.full_name == "Meera Iyer"
        finally:
            with restarted._pool.connection() as conn:
                with conn.transaction():
                    conn.execute("DELETE FROM public.patients WHERE user_id = %s", (uid,))
                    conn.execute("DELETE FROM public.activity_history WHERE user_id = %s", (uid,))
                    conn.execute("DELETE FROM public.notifications WHERE user_id = %s", (uid,))
                    conn.execute("DELETE FROM public.user_profiles WHERE user_id = %s", (uid,))
            restarted.close()
    except Exception:
        store.close()
        raise


def test_bounded_rate_limiter_eviction():
    from backend.api.security import InMemoryRateLimiter

    limiter = InMemoryRateLimiter(window_seconds=60.0, max_keys=3)
    assert limiter.check_and_record("k1", 5)[0] is True
    assert limiter.check_and_record("k2", 5)[0] is True
    assert limiter.check_and_record("k3", 5)[0] is True
    assert limiter.check_and_record("k4", 5)[0] is True
    assert len(limiter._hits) <= 3
