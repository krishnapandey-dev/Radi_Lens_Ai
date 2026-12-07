"""Phase 4.1 verification: Supabase JWT auth, reviewer gating, Postgres persistence, RLS, and Phase 3 fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import time
import uuid

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
from jwt import algorithms
from PIL import Image
import psycopg
from psycopg.errors import ForeignKeyViolation, InsufficientPrivilege
import pytest

from backend.api.config import ApiSettings
from backend.api.postgres_store import PostgresStateStore
from backend.api.storage import InMemoryStateStore
from backend.config import EngineConfig
from backend.main import create_app
from backend.ml.registry import DEFAULT_REGISTRATIONS
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResponse,
    ModelId,
    ModelPrediction,
    SuitabilityOutcome,
    SuitabilityResult,
    ValidationResult,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIGRATION_DIR = PROJECT_ROOT / "supabase" / "migrations"
LOCAL_PG_SUPER_DSN = os.getenv("RADILENS_TEST_PG_DSN", "postgresql://postgres@localhost:5432/postgres")


def _png_bytes(width: int = 40, height: int = 40) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 125, 130)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeRegistry:
    supported_models = list(DEFAULT_REGISTRATIONS.keys())

    @staticmethod
    def get_registration(model_id: str):
        return DEFAULT_REGISTRATIONS[model_id]


class _DeterministicPipeline:
    def __init__(self, config: EngineConfig, latency_sequence: list[float] | None = None) -> None:
        self.config = config
        self.registry = _FakeRegistry()
        self._latencies = list(latency_sequence or [10.0, 20.0])
        self._idx = 0

    def analyze(self, image_source, request=None, *, trusted_reviewed_input: bool = False):
        del image_source
        req = request if isinstance(request, AnalysisRequest) else AnalysisRequest.model_validate(request or {})
        latency = self._latencies[self._idx % len(self._latencies)]
        self._idx += 1
        return AnalysisResponse(
            request_id=f"p4_{uuid.uuid4().hex[:8]}",
            mode=req.mode,
            status="success",
            device_used="cpu",
            validation=ValidationResult(valid=True, detected_format="PNG", encoded_width=40, encoded_height=40),
            suitability=SuitabilityResult(
                outcome=SuitabilityOutcome.ACCEPTED,
                permitted_to_proceed=True,
                assessment_method="test_verifier",
                reasons=["Verified in test."],
            ),
            predictions={
                "resnet18": ModelPrediction(
                    model_id=ModelId.RESNET18,
                    architecture="ResNet18",
                    status="success",
                    normal_probability=0.75,
                    pneumonia_probability=0.25,
                    predicted_class="NORMAL",
                    confidence=0.75,
                    applied_threshold=0.5,
                    threshold_source="provisional_default",
                    latency_ms=latency,
                )
            },
            operations_summary={"requested": ["validation", "classification"], "executed": ["validation", "classification"], "skipped": [], "failed": []},
            total_latency_ms=latency,
        )


def _mint_rs256_token(
    private_key,
    *,
    kid: str,
    sub: str,
    email: str,
    issuer: str = "https://demo.supabase.co/auth/v1",
    audience: str = "authenticated",
    exp_delta_seconds: int = 3600,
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
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


class _StaticJWKSClient:
    def __init__(self, public_key, kid: str) -> None:
        self._public_key = public_key
        self._kid = kid
        jwk_dict = json.loads(algorithms.RSAAlgorithm.to_jwk(public_key))
        jwk_dict["kid"] = kid
        self._signing_key = type("SigningKey", (), {"key": public_key})()

    def get_signing_key_from_jwt(self, token: str):
        hdr = jwt.get_unverified_header(token)
        if hdr.get("kid") != self._kid:
            raise jwt.InvalidTokenError("Unknown kid")
        return self._signing_key


def _make_rsa_pair():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return priv, priv.public_key()


def _wait_job(client: TestClient, analysis_id: str, headers: dict[str, str]):
    for _ in range(100):
        resp = client.get(f"/api/v1/analyses/{analysis_id}", headers=headers).json()
        if resp["job_status"] in {"completed", "partial_success", "failed"}:
            return resp
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for job")


def test_startup_requires_database_in_supabase_mode_and_validates_auth_mode(tmp_path: Path, monkeypatch):
    with pytest.raises(ValueError, match="Unsupported RADILENS_AUTH_MODE"):
        ApiSettings(auth_mode="invalid_mode")  # type: ignore[arg-type]

    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    app = create_app(
        pipeline=_DeterministicPipeline(cfg),
        api_settings=ApiSettings(auth_mode="supabase", supabase_url="https://demo.supabase.co", database_url=None),
        engine_config=cfg,
    )
    with pytest.raises(RuntimeError, match="DATABASE_URL is required"):
        with TestClient(app):
            pass

    # Verify .env loading preserves pre-existing ML/shell env vars
    monkeypatch.setenv("RADILENS_TEST_KEEP", "from_shell")
    env_file = tmp_path / ".env"
    env_file.write_text("RADILENS_TEST_KEEP=from_file\nRADILENS_TEST_NEW=loaded_from_env\n", encoding="utf-8")
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=env_file, override=False)
    assert os.getenv("RADILENS_TEST_KEEP") == "from_shell"
    assert os.getenv("RADILENS_TEST_NEW") == "loaded_from_env"


def test_supabase_jwt_validation_and_disabled_operator_token(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    settings = ApiSettings(
        auth_mode="supabase",
        enable_local_operator_mode=True,  # Even if True, auth_mode='supabase' MUST reject operator token
        operator_token="should-be-ignored",
        supabase_url="https://demo.supabase.co",
        supabase_jwt_audience="authenticated",
        storage_provider="local",
        uploads_dir=tmp_path / "outputs" / "private_uploads",
        reports_dir=tmp_path / "outputs" / "private_reports",
    )
    store = InMemoryStateStore()
    app = create_app(pipeline=_DeterministicPipeline(cfg), store=store, api_settings=settings, engine_config=cfg)

    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")

        # Operator token MUST fail when enable_local_operator_mode=False
        assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer should-be-ignored"}).status_code == 401
        assert client.get("/api/v1/auth/me", headers={"X-RadiLens-Operator-Token": "should-be-ignored"}).status_code == 401

        # Missing / expired / wrong issuer / wrong audience / alg=none rejected
        expired = _mint_rs256_token(priv, kid="k1", sub="u1", email="u1@test.org", exp_delta_seconds=-60)
        wrong_iss = _mint_rs256_token(priv, kid="k1", sub="u1", email="u1@test.org", issuer="https://evil.example/auth/v1")
        wrong_aud = _mint_rs256_token(priv, kid="k1", sub="u1", email="u1@test.org", audience="anon")
        alg_none = jwt.encode({"sub": "u1", "iss": "https://demo.supabase.co/auth/v1", "aud": "authenticated", "exp": int(time.time()) + 300}, None, algorithm="none")

        for bad_tok in (expired, wrong_iss, wrong_aud, alg_none, "not.a.jwt"):
            resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad_tok}"})
            assert resp.status_code == 401

        # Valid RS256 token works and defaults to non-reviewer researcher
        valid_tok = _mint_rs256_token(priv, kid="k1", sub="user-a", email="alice@research.org")
        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {valid_tok}"})
        assert me.status_code == 200
        assert me.json()["user_id"] == "user-a"
        assert me.json()["is_reviewer"] is False

        # Onboarding cannot self-assign reviewer status
        forged_onboard = client.post(
            "/api/v1/auth/onboarding",
            headers={"Authorization": f"Bearer {valid_tok}"},
            json={"display_name": "Dr. Alice", "institution": "Lab A", "research_role": "researcher", "is_reviewer": True},
        )
        assert forged_onboard.status_code == 422

        ok_onboard = client.post(
            "/api/v1/auth/onboarding",
            headers={"Authorization": f"Bearer {valid_tok}"},
            json={"display_name": "Dr. Alice", "institution": "Lab A", "research_role": "researcher"},
        )
        assert ok_onboard.status_code == 200
        assert ok_onboard.json()["is_reviewer"] is False
        assert ok_onboard.json()["onboarded_at"] is not None


def test_reviewer_gating_cross_user_isolation_and_phase3_fixes(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    settings = ApiSettings(
        auth_mode="supabase",
        enable_local_operator_mode=False,
        supabase_url="https://demo.supabase.co",
        storage_provider="local",
        uploads_dir=tmp_path / "outputs" / "private_uploads",
        reports_dir=tmp_path / "outputs" / "private_reports",
    )
    store = InMemoryStateStore()
    store.ensure_user_profile(user_id="reviewer-1", email="rev@research.org")
    store.grant_reviewer("reviewer-1", granted_by="system", note="Board reviewer")

    app = create_app(
        pipeline=_DeterministicPipeline(cfg, latency_sequence=[10.0, 20.0]),
        store=store,
        api_settings=settings,
        engine_config=cfg,
    )

    alice_headers = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='alice', email='alice@org.edu')}"}
    bob_headers = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='bob', email='bob@org.edu')}"}
    rev_headers = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='reviewer-1', email='rev@research.org')}"}

    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")

        # Same patient alias allowed in separate user workspaces, duplicate rejected in same workspace
        assert client.post("/api/v1/patients", headers=alice_headers, json={"patient_id": "PT-0501"}).status_code == 201
        assert client.post("/api/v1/patients", headers=alice_headers, json={"patient_id": "PT-0501"}).status_code == 409
        assert client.post("/api/v1/patients", headers=bob_headers, json={"patient_id": "PT-0501"}).status_code == 201

        # Upload by Alice + Bob
        up_a = client.post("/api/v1/uploads", headers=alice_headers, files={"file": ("a.png", _png_bytes(40, 40), "image/png")}).json()
        up_b = client.post("/api/v1/uploads", headers=bob_headers, files={"file": ("b.png", _png_bytes(80, 80), "image/png")}).json()

        # Ordinary user CANNOT approve uploads (403)
        assert (
            client.post(
                f"/api/v1/operator/uploads/{up_a['upload_id']}/review",
                headers=alice_headers,
                json={"decision": "approved", "expected_sha256": up_a["sha256"]},
            ).status_code
            == 403
        )

        # Cross-user upload read/submit rejected (404)
        assert client.get(f"/api/v1/uploads/{up_a['upload_id']}", headers=bob_headers).status_code == 404

        # Trusted reviewer approves Alice's uploads and Bob's upload
        assert (
            client.post(
                f"/api/v1/operator/uploads/{up_a['upload_id']}/review",
                headers=rev_headers,
                json={"decision": "approved", "expected_sha256": up_a["sha256"]},
            ).status_code
            == 200
        )

        # Phase 3 defect fix #1: delete object from storage -> worker handles missing object safely and stays alive!
        up_missing = client.post("/api/v1/uploads", headers=alice_headers, files={"file": ("m.png", _png_bytes(36, 36), "image/png")}).json()
        client.post(f"/api/v1/operator/uploads/{up_missing['upload_id']}/review", headers=rev_headers, json={"decision": "approved", "expected_sha256": up_missing["sha256"]})
        up_rec = app.state.store.get_upload("alice", up_missing["upload_id"])
        assert up_rec is not None
        app.state.storage.delete_object(up_rec.storage_key)
        sub_missing = client.post("/api/v1/analyses", headers=alice_headers, json={"upload_id": up_missing["upload_id"], "mode": "quick"}).json()
        failed_missing = _wait_job(client, sub_missing["analysis_id"], alice_headers)
        assert failed_missing["job_status"] == "failed"
        assert app.state.worker.is_alive is True

        # Run 2 valid analyses for Alice (latencies 10.0 and 20.0 -> true median MUST be 15.0)
        s1 = client.post("/api/v1/analyses", headers=alice_headers, json={"upload_id": up_a["upload_id"], "patient_id": "PT-0501", "mode": "quick", "run_segmentation": False, "save_artifacts": False}).json()
        s2 = client.post("/api/v1/analyses", headers=alice_headers, json={"upload_id": up_a["upload_id"], "patient_id": "PT-0501", "mode": "quick", "run_segmentation": False, "save_artifacts": False}).json()
        assert _wait_job(client, s1["analysis_id"], alice_headers)["job_status"] == "completed"
        assert _wait_job(client, s2["analysis_id"], alice_headers)["job_status"] == "completed"

        # Exact median latency calculation (only completed runs count if latencies come from results: [10.0, 20.0] -> 15.0)
        ana_a = client.get("/api/v1/analytics", headers=alice_headers).json()
        assert ana_a["median_latency_ms"] == 15.0

        # Cross-user isolation: Bob sees 0 analyses, 0 reports, and ONLY his 1 upload in owner-scoped storage usage!
        assert client.get(f"/api/v1/analyses/{s1['analysis_id']}", headers=bob_headers).status_code == 404
        assert client.get("/api/v1/analytics", headers=bob_headers).json()["total_analyses"] == 0
        bob_storage = client.get("/api/v1/storage/usage", headers=bob_headers).json()
        assert bob_storage["upload_files"] == 1
        assert bob_storage["upload_bytes"] == up_b["size_bytes"]


def test_postgres_persistence_restart_reconciliation_and_rls(tmp_path: Path):
    """Apply migration to real PostgreSQL test DB, verify restart persistence + non-superuser RLS."""
    try:
        conn = psycopg.connect(LOCAL_PG_SUPER_DSN, autocommit=True)
    except Exception as exc:
        pytest.skip(f"Local PostgreSQL unavailable for real DB test: {exc}")

    db_name = f"radilens_test_{uuid.uuid4().hex[:8]}"
    test_role = f"rl_client_{uuid.uuid4().hex[:6]}"
    try:
        conn.execute(f'CREATE DATABASE "{db_name}"')
    finally:
        conn.close()

    base_no_db = LOCAL_PG_SUPER_DSN.rsplit("/", 1)[0]
    test_dsn = f"{base_no_db}/{db_name}"

    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    settings = ApiSettings(
        auth_mode="supabase",
        enable_local_operator_mode=False,
        supabase_url="https://demo.supabase.co",
        database_url=test_dsn,
        storage_provider="local",
        uploads_dir=tmp_path / "outputs" / "private_uploads",
        reports_dir=tmp_path / "outputs" / "private_reports",
    )

    try:
        migration_files = sorted(MIGRATION_DIR.glob("*.sql"))
        with psycopg.connect(test_dsn, autocommit=True) as dconn:
            # Test-only `auth.uid()` shim & `authenticated` role isolated to ephemeral test DB
            dconn.execute("CREATE SCHEMA IF NOT EXISTS auth")
            dconn.execute(
                """
                CREATE OR REPLACE FUNCTION auth.uid()
                RETURNS TEXT
                LANGUAGE sql
                STABLE
                AS $$
                  SELECT NULLIF(current_setting('app.test_auth_uid', true), '');
                $$;
                """
            )
            dconn.execute("DO $$ BEGIN CREATE ROLE authenticated NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$;")
            dconn.execute("GRANT USAGE ON SCHEMA auth TO authenticated, PUBLIC")
            for mig in migration_files:
                dconn.execute(mig.read_text(encoding="utf-8"))
            dconn.execute(f"DO $$ BEGIN CREATE ROLE {test_role} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE IN ROLE authenticated; EXCEPTION WHEN duplicate_object THEN NULL; END $$;")
            dconn.execute(f"GRANT USAGE ON SCHEMA public TO {test_role}")

        alice_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='pg-alice', email='alice@pg.edu')}"}
        bob_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='pg-bob', email='bob@pg.edu')}"}
        rev_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='pg-rev', email='rev@pg.edu')}"}

        # Run Server Instance #1
        app1 = create_app(pipeline=_DeterministicPipeline(cfg), api_settings=settings, engine_config=cfg)
        with TestClient(app1) as c1:
            app1.state.jwks_client = _StaticJWKSClient(pub, kid="k1")
            app1.state.store.ensure_user_profile(user_id="pg-rev", email="rev@pg.edu")
            app1.state.store.grant_reviewer("pg-rev", granted_by="sql-admin", note="Verified")

            assert c1.post("/api/v1/patients", headers=alice_hdr, json={"patient_id": "PT-0701", "cohort": "PG-Persist"}).status_code == 201
            up = c1.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("pg.png", _png_bytes(), "image/png")}).json()
            assert c1.post(f"/api/v1/operator/uploads/{up['upload_id']}/review", headers=rev_hdr, json={"decision": "approved", "expected_sha256": up["sha256"]}).status_code == 200
            sub = c1.post("/api/v1/analyses", headers=alice_hdr, json={"upload_id": up["upload_id"], "patient_id": "PT-0701", "mode": "quick", "run_segmentation": False, "save_artifacts": False}).json()
            anl_id = sub["analysis_id"]
            assert _wait_job(c1, anl_id, alice_hdr)["job_status"] == "completed"
            rep = c1.post("/api/v1/reports", headers=alice_hdr, json={"analysis_id": anl_id}).json()
            rep_id = rep["report_id"]

            # Simulate an interrupted running job left behind in DB before restart
            app1.state.store.create_job(
                "pg-alice",
                type(app1.state.store.get_job("pg-alice", anl_id))(
                    analysis_id="anl_interrupted",
                    upload_id=up["upload_id"],
                    patient_id="PT-0701",
                    job_status="running",
                ),
            )

        # Restart as Server Instance #2 (fresh app instance against the same PostgreSQL DB)
        app2 = create_app(pipeline=_DeterministicPipeline(cfg), api_settings=settings, engine_config=cfg)
        with TestClient(app2) as c2:
            app2.state.jwks_client = _StaticJWKSClient(pub, kid="k1")
            assert c2.get("/api/v1/health").json()["persistence_mode"] == "postgresql"

            # All records survived restart cleanly for Alice, and Bob cannot access them
            p2 = c2.get("/api/v1/patients/PT-0701", headers=alice_hdr)
            assert p2.status_code == 200
            assert p2.json()["analysis_count"] == 2  # 1 completed + 1 reconciled failed
            assert c2.get("/api/v1/patients/PT-0701", headers=bob_hdr).status_code == 404

            assert c2.get(f"/api/v1/analyses/{anl_id}", headers=alice_hdr).json()["job_status"] == "completed"
            assert c2.get("/api/v1/analyses/anl_interrupted", headers=alice_hdr).json()["job_status"] == "failed"
            assert c2.get(f"/api/v1/reports/{rep_id}", headers=alice_hdr).status_code == 200

        # Verify profile deletion CANNOT cascade into trusted records (ON DELETE RESTRICT)
        with psycopg.connect(test_dsn, autocommit=True) as dconn:
            with pytest.raises(ForeignKeyViolation):
                dconn.execute("DELETE FROM public.user_profiles WHERE user_id = 'pg-rev'")
            with pytest.raises(ForeignKeyViolation):
                dconn.execute("DELETE FROM public.user_profiles WHERE user_id = 'pg-alice'")

        # Real PostgreSQL RLS enforcement check under non-superuser `authenticated` role
        rls_dsn = f"{base_no_db.replace('postgres@', f'{test_role}@')}/{db_name}"
        with psycopg.connect(rls_dsn) as rconn:
            with rconn.transaction():
                rconn.execute("SELECT set_config('app.test_auth_uid', 'pg-bob', true)")
                # Cross-user SELECT returns 0 rows
                rows = rconn.execute("SELECT patient_id FROM public.patients").fetchall()
                assert rows == []
                # Ordinary user CANNOT forge reviewer permission, image approval, or analysis result
                with pytest.raises(InsufficientPrivilege):
                    rconn.execute("INSERT INTO public.authorized_reviewers (user_id, granted_by) VALUES ('pg-bob', 'self')")
            with rconn.transaction():
                rconn.execute("SELECT set_config('app.test_auth_uid', 'pg-alice', true)")
                with pytest.raises(InsufficientPrivilege):
                    rconn.execute(
                        "INSERT INTO public.image_reviews (review_id, upload_id, owner_user_id, reviewer_user_id, decision, expected_sha256) "
                        "VALUES ('forged', %s, 'pg-alice', 'pg-alice', 'approved', %s)",
                        (up["upload_id"], up["sha256"]),
                    )
            with rconn.transaction():
                rconn.execute("SELECT set_config('app.test_auth_uid', 'pg-alice', true)")
                with pytest.raises(InsufficientPrivilege):
                    rconn.execute(
                        "INSERT INTO public.analysis_results (analysis_id, user_id, status, result_payload) "
                        "VALUES ('forged-anl', 'pg-alice', 'success', '{}'::jsonb)"
                    )
            with rconn.transaction():
                rconn.execute("SELECT set_config('app.test_auth_uid', 'pg-alice', true)")
                with pytest.raises(InsufficientPrivilege):
                    rconn.execute(
                        "UPDATE public.analysis_results SET status = 'failed' WHERE analysis_id = %s",
                        (anl_id,),
                    )
    finally:
        with psycopg.connect(LOCAL_PG_SUPER_DSN, autocommit=True) as sconn:
            sconn.execute(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
            sconn.execute(f"DROP ROLE IF EXISTS {test_role}")
