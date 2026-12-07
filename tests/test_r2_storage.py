from __future__ import annotations

import io
import time
import uuid
import zipfile
from pathlib import Path

import jwt
import psycopg
import pytest
from botocore.exceptions import ClientError
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from PIL import Image
from psycopg.errors import ForeignKeyViolation, InsufficientPrivilege

from backend.api.config import ApiSettings
from backend.api.object_storage import R2ObjectStorage
from backend.api.storage import InMemoryStateStore
from backend.config import EngineConfig
from backend.main import create_app
from tests.test_api_v2_saas import _SaaSTestPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
MIGRATION_1 = REPO_ROOT / "supabase" / "migrations" / "202612070001_initial_radilens_schema.sql"
MIGRATION_2 = REPO_ROOT / "supabase" / "migrations" / "202612070002_phase42_r2_and_profile_safety.sql"
LOCAL_PG_SUPER_DSN = "postgresql://postgres@localhost:5432/postgres"


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(110, 140, 175)).save(buf, format="PNG")
    return buf.getvalue()


def _make_rsa_pair():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return priv, priv.public_key()


def _mint_rs256_token(priv, *, kid: str, sub: str, email: str) -> str:
    now = int(time.time())
    payload = {
        "sub": sub,
        "email": email,
        "iss": "https://demo.supabase.co/auth/v1",
        "aud": "authenticated",
        "iat": now,
        "exp": now + 600,
    }
    return jwt.encode(payload, priv, algorithm="RS256", headers={"kid": kid})


class _StaticJWKSClient:
    def __init__(self, public_key, kid: str = "k1"):
        self._signing_key = type("_Key", (), {"key": public_key})()
        self._kid = kid

    def get_signing_key_from_jwt(self, token: str):
        header = jwt.get_unverified_header(token)
        if header.get("kid") != self._kid:
            raise jwt.PyJWKClientError("Unknown kid")
        return self._signing_key


class FakeR2Client:
    """In-memory boto3-compatible S3 mock for R2 unit/integration tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self.fail_get_for_keys: set[str] = set()

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str = "application/octet-stream", **kwargs):
        data = Body.read() if hasattr(Body, "read") else bytes(Body)
        self.objects[(Bucket, Key)] = (data, ContentType)
        return {"ETag": '"mock-etag"'}

    def get_object(self, *, Bucket: str, Key: str, **kwargs):
        if Key in self.fail_get_for_keys:
            raise RuntimeError("Simulated R2 transient read failure")
        item = self.objects.get((Bucket, Key))
        if item is None:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "Not Found"}}, "GetObject")
        data, ctype = item
        return {"Body": io.BytesIO(data), "ContentType": ctype, "ContentLength": len(data)}

    def head_object(self, *, Bucket: str, Key: str, **kwargs):
        item = self.objects.get((Bucket, Key))
        if item is None:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        data, ctype = item
        return {"ContentLength": len(data), "ContentType": ctype}

    def delete_object(self, *, Bucket: str, Key: str, **kwargs):
        self.objects.pop((Bucket, Key), None)
        return {}


def _wait_job(client: TestClient, analysis_id: str, headers: dict[str, str]):
    for _ in range(120):
        resp = client.get(f"/api/v1/analyses/{analysis_id}", headers=headers).json()
        if resp["job_status"] in {"completed", "partial_success", "failed"}:
            return resp
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for job")


def test_r2_startup_requires_credentials_and_never_falls_back(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported RADILENS_STORAGE_PROVIDER"):
        ApiSettings(storage_provider="unknown_store")  # type: ignore[arg-type]

    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    app = create_app(
        pipeline=_SaaSTestPipeline(cfg),
        store=InMemoryStateStore(),
        api_settings=ApiSettings(
            auth_mode="local_dev",
            enable_local_operator_mode=True,
            operator_token="dev-tok",
            storage_provider="r2",
            r2_account_id=None,
            r2_access_key_id=None,
            r2_secret_access_key=None,
            r2_endpoint_url=None,
        ),
        engine_config=cfg,
    )
    with pytest.raises(RuntimeError, match="R2_ACCESS_KEY_ID"):
        with TestClient(app):
            pass


def test_r2_upload_read_delete_conflict_and_cross_user_isolation(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    fake_s3 = FakeR2Client()
    r2 = R2ObjectStorage(
        bucket_name="radilens-private",
        access_key_id="k",
        secret_access_key="s",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        client=fake_s3,
    )
    store = InMemoryStateStore()
    store.ensure_user_profile(user_id="rev-1", email="rev@org.edu")
    store.grant_reviewer("rev-1", granted_by="system", note="Reviewer")

    settings = ApiSettings(
        auth_mode="supabase",
        enable_local_operator_mode=False,
        supabase_url="https://demo.supabase.co",
        storage_provider="r2",
        r2_bucket_name="radilens-private",
        uploads_dir=tmp_path / "uploads",
        reports_dir=tmp_path / "reports",
    )
    app = create_app(
        pipeline=_SaaSTestPipeline(cfg),
        store=store,
        api_settings=settings,
        engine_config=cfg,
        storage=r2,
    )
    alice_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='alice', email='alice@org.edu')}"}
    bob_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='bob', email='bob@org.edu')}"}
    rev_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='rev-1', email='rev@org.edu')}"}

    raw_png = _png_bytes(48, 48)
    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")
        assert client.get("/api/v1/health").json()["storage_provider"] == "r2"

        up = client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("cxr.png", raw_png, "image/png")}).json()
        up_rec = store.get_upload("alice", up["upload_id"])
        assert up_rec is not None
        assert ("radilens-private", up_rec.storage_key) in fake_s3.objects

        # Owner can read raw image; Bob gets 404 on metadata, image, and delete
        img_resp = client.get(f"/api/v1/uploads/{up['upload_id']}/image", headers=alice_hdr)
        assert img_resp.status_code == 200
        assert img_resp.content == raw_png
        assert client.get(f"/api/v1/uploads/{up['upload_id']}", headers=bob_hdr).status_code == 404
        assert client.get(f"/api/v1/uploads/{up['upload_id']}/image", headers=bob_hdr).status_code == 404
        assert client.delete(f"/api/v1/uploads/{up['upload_id']}", headers=bob_hdr).status_code == 404

        # Unreferenced upload can be deleted cleanly from R2 + metadata
        up_del = client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("del.png", raw_png, "image/png")}).json()
        del_rec = store.get_upload("alice", up_del["upload_id"])
        assert del_rec is not None
        assert client.delete(f"/api/v1/uploads/{up_del['upload_id']}", headers=alice_hdr).status_code == 204
        assert ("radilens-private", del_rec.storage_key) not in fake_s3.objects

        # Upload referenced by an analysis returns 409 Conflict on DELETE
        assert client.post(
            f"/api/v1/operator/uploads/{up['upload_id']}/review",
            headers=rev_hdr,
            json={"decision": "approved", "expected_sha256": up["sha256"]},
        ).status_code == 200
        sub = client.post("/api/v1/analyses", headers=alice_hdr, json={"upload_id": up["upload_id"], "mode": "quick"}).json()
        assert _wait_job(client, sub["analysis_id"], alice_hdr)["job_status"] == "completed"
        assert client.delete(f"/api/v1/uploads/{up['upload_id']}", headers=alice_hdr).status_code == 409


def test_r2_tampered_bytes_rejected_and_worker_resilient_on_r2_error(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    fake_s3 = FakeR2Client()
    r2 = R2ObjectStorage(
        bucket_name="radilens-private",
        access_key_id="k",
        secret_access_key="s",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        client=fake_s3,
    )
    store = InMemoryStateStore()
    store.ensure_user_profile(user_id="rev-1", email="rev@org.edu")
    store.grant_reviewer("rev-1", granted_by="system")

    pipeline = _SaaSTestPipeline(cfg)
    app = create_app(
        pipeline=pipeline,
        store=store,
        api_settings=ApiSettings(
            auth_mode="supabase",
            enable_local_operator_mode=False,
            supabase_url="https://demo.supabase.co",
            storage_provider="r2",
            r2_bucket_name="radilens-private",
            uploads_dir=tmp_path / "uploads",
            reports_dir=tmp_path / "reports",
        ),
        engine_config=cfg,
        storage=r2,
    )
    alice_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='alice', email='alice@org.edu')}"}
    rev_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='rev-1', email='rev@org.edu')}"}

    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")

        # 1. Tamper object bytes in R2 after approval -> SHA-256 mismatch fails job before inference
        up_tamper = client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("t.png", _png_bytes(40, 40), "image/png")}).json()
        client.post(
            f"/api/v1/operator/uploads/{up_tamper['upload_id']}/review",
            headers=rev_hdr,
            json={"decision": "approved", "expected_sha256": up_tamper["sha256"]},
        )
        tamper_rec = store.get_upload("alice", up_tamper["upload_id"])
        assert tamper_rec is not None
        fake_s3.objects[("radilens-private", tamper_rec.storage_key)] = (b"tampered-bytes", "image/png")
        sub1 = client.post("/api/v1/analyses", headers=alice_hdr, json={"upload_id": up_tamper["upload_id"], "mode": "quick"}).json()
        res1 = _wait_job(client, sub1["analysis_id"], alice_hdr)
        assert res1["job_status"] == "failed"
        assert len(pipeline.calls) == 0
        assert app.state.worker.is_alive is True

        # 2. Simulate transient R2 read failure -> worker marks failed and stays alive
        up_err = client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("e.png", _png_bytes(44, 44), "image/png")}).json()
        client.post(
            f"/api/v1/operator/uploads/{up_err['upload_id']}/review",
            headers=rev_hdr,
            json={"decision": "approved", "expected_sha256": up_err["sha256"]},
        )
        err_rec = store.get_upload("alice", up_err["upload_id"])
        assert err_rec is not None
        fake_s3.fail_get_for_keys.add(err_rec.storage_key)
        sub2 = client.post("/api/v1/analyses", headers=alice_hdr, json={"upload_id": up_err["upload_id"], "mode": "quick"}).json()
        res2 = _wait_job(client, sub2["analysis_id"], alice_hdr)
        assert res2["job_status"] == "failed"
        assert app.state.worker.is_alive is True


def test_r2_artifacts_and_pdf_persistence_with_temp_cleanup(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    fake_s3 = FakeR2Client()
    r2 = R2ObjectStorage(
        bucket_name="radilens-private",
        access_key_id="k",
        secret_access_key="s",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        client=fake_s3,
    )
    store = InMemoryStateStore()
    store.ensure_user_profile(user_id="rev-1", email="rev@org.edu")
    store.grant_reviewer("rev-1", granted_by="system")

    app = create_app(
        pipeline=_SaaSTestPipeline(cfg),
        store=store,
        api_settings=ApiSettings(
            auth_mode="supabase",
            enable_local_operator_mode=False,
            supabase_url="https://demo.supabase.co",
            storage_provider="r2",
            r2_bucket_name="radilens-private",
            uploads_dir=tmp_path / "uploads",
            reports_dir=tmp_path / "reports",
        ),
        engine_config=cfg,
        storage=r2,
    )
    alice_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='alice', email='alice@org.edu')}"}
    rev_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='rev-1', email='rev@org.edu')}"}

    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")
        up = client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("cxr.png", _png_bytes(), "image/png")}).json()
        client.post(
            f"/api/v1/operator/uploads/{up['upload_id']}/review",
            headers=rev_hdr,
            json={"decision": "approved", "expected_sha256": up["sha256"]},
        )
        sub = client.post(
            "/api/v1/analyses",
            headers=alice_hdr,
            json={"upload_id": up["upload_id"], "mode": "detailed", "run_segmentation": True, "save_artifacts": True},
        ).json()
        anl_id = sub["analysis_id"]
        done = _wait_job(client, anl_id, alice_hdr)
        assert done["job_status"] == "completed"

        # Artifacts persisted to R2 and readable via API
        arts = store.get_artifacts("alice", anl_id)
        assert len(arts) >= 2
        for art in arts:
            assert ("radilens-private", str(art.file_path)) in fake_s3.objects
            art_resp = client.get(f"/api/v1/analyses/{anl_id}/artifacts/{art.item.artifact_id}", headers=alice_hdr)
            assert art_resp.status_code == 200

        # Local temp pipeline output dir cleaned up after R2 upload
        leftover_files = [p for p in cfg.outputs_dir.rglob("*") if p.is_file()]
        assert leftover_files == []

        # Generate PDF report -> persisted in R2, downloadable, no local PDF left behind
        rep = client.post("/api/v1/reports", headers=alice_hdr, json={"analysis_id": anl_id}).json()
        rep_rec = store.get_report("alice", rep["report_id"])
        assert rep_rec is not None
        assert ("radilens-private", str(rep_rec.file_path)) in fake_s3.objects
        dl = client.get(f"/api/v1/reports/{rep['report_id']}/pdf", headers=alice_hdr)
        assert dl.status_code == 200
        assert dl.headers["content-type"].startswith("application/pdf")
        assert dl.content.startswith(b"%PDF")


def test_storage_quotas_and_owner_isolated_usage_and_export(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    fake_s3 = FakeR2Client()
    r2 = R2ObjectStorage(
        bucket_name="radilens-private",
        access_key_id="k",
        secret_access_key="s",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        client=fake_s3,
    )
    small_png = _png_bytes(16, 16)
    big_png = _png_bytes(256, 256)
    per_user_cap = len(small_png) * 2 + 20
    global_cap = len(small_png) * 2 + 20

    app = create_app(
        pipeline=_SaaSTestPipeline(cfg),
        store=InMemoryStateStore(),
        api_settings=ApiSettings(
            auth_mode="supabase",
            enable_local_operator_mode=False,
            supabase_url="https://demo.supabase.co",
            storage_provider="r2",
            r2_bucket_name="radilens-private",
            per_user_storage_budget_bytes=per_user_cap,
            global_storage_budget_bytes=global_cap,
            max_export_bytes=1024 * 1024,
            uploads_dir=tmp_path / "uploads",
            reports_dir=tmp_path / "reports",
        ),
        engine_config=cfg,
        storage=r2,
    )
    alice_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='alice', email='alice@org.edu')}"}
    bob_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='bob', email='bob@org.edu')}"}

    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")

        # Alice small upload succeeds
        assert client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("ok.png", small_png, "image/png")}).status_code == 201
        # Alice big upload exceeds per-user cap -> 413 and does not leak object or reservation
        before_count = len(fake_s3.objects)
        assert client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("big.png", big_png, "image/png")}).status_code == 413
        assert len(fake_s3.objects) == before_count

        # Bob first small upload succeeds; second exceeds global cap -> 413
        assert client.post("/api/v1/uploads", headers=bob_hdr, files={"file": ("b1.png", small_png, "image/png")}).status_code == 201
        assert client.post("/api/v1/uploads", headers=bob_hdr, files={"file": ("b2.png", small_png, "image/png")}).status_code == 413

        # Usage endpoint is owner-isolated and reports quota + billing disclaimer
        usage = client.get("/api/v1/storage/usage", headers=alice_hdr).json()
        assert usage["upload_files"] == 1
        assert usage["upload_bytes"] == len(small_png)
        assert usage["per_user_budget_bytes"] == per_user_cap
        assert usage["global_budget_bytes"] == global_cap
        assert usage["storage_provider"] == "r2"
        assert "billing risk" in usage["persistence_warning"].lower()

        # Export ZIP is owner-isolated
        assert client.post("/api/v1/patients", headers=alice_hdr, json={"patient_id": "PT-0101"}).status_code == 201
        assert client.post("/api/v1/patients", headers=bob_hdr, json={"patient_id": "PT-0202"}).status_code == 201
        exp = client.get("/api/v1/export", headers=alice_hdr)
        assert exp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
            records_json = zf.read("research_records.json").decode("utf-8")
            assert "PT-0101" in records_json
            assert "PT-0202" not in records_json


def test_phase42_migration_profile_safety_and_grants():
    try:
        conn = psycopg.connect(LOCAL_PG_SUPER_DSN, autocommit=True)
    except Exception as exc:
        pytest.skip(f"Local PostgreSQL unavailable for migration test: {exc}")

    db_name = f"radilens_p42_{uuid.uuid4().hex[:8]}"
    test_role = f"rl_p42_{uuid.uuid4().hex[:6]}"
    try:
        conn.execute(f'CREATE DATABASE "{db_name}"')
    finally:
        conn.close()

    base_no_db = LOCAL_PG_SUPER_DSN.rsplit("/", 1)[0]
    test_dsn = f"{base_no_db}/{db_name}"
    try:
        with psycopg.connect(test_dsn, autocommit=True) as dconn:
            dconn.execute("CREATE SCHEMA IF NOT EXISTS auth")
            dconn.execute(
                """
                CREATE OR REPLACE FUNCTION auth.uid()
                RETURNS TEXT LANGUAGE sql STABLE
                AS $$ SELECT NULLIF(current_setting('app.test_auth_uid', true), ''); $$;
                """
            )
            dconn.execute("DO $$ BEGIN CREATE ROLE authenticated NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$;")
            dconn.execute("GRANT USAGE ON SCHEMA auth TO authenticated, PUBLIC")
            dconn.execute(MIGRATION_1.read_text(encoding="utf-8"))
            dconn.execute(MIGRATION_2.read_text(encoding="utf-8"))
            dconn.execute(
                f"DO $$ BEGIN CREATE ROLE {test_role} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE IN ROLE authenticated; "
                "EXCEPTION WHEN duplicate_object THEN NULL; END $$;"
            )
            dconn.execute(f"GRANT USAGE ON SCHEMA public TO {test_role}")

            # Seed profile + patient + notification + activity_history
            dconn.execute("INSERT INTO public.user_profiles (user_id, email, display_name) VALUES ('u-del', 'u@org.edu', 'User Del')")
            dconn.execute("INSERT INTO public.patients (user_id, patient_id) VALUES ('u-del', 'PT-DEL')")
            dconn.execute("INSERT INTO public.notifications (notification_id, user_id, kind, title, message) VALUES ('n1', 'u-del', 'info', 't', 'm')")
            dconn.execute("INSERT INTO public.activity_history (event_id, user_id, event, context, status) VALUES ('e1', 'u-del', 'Patient', 'PT-DEL', 'Saved')")

            # Verify content_type columns exist
            cols = {
                row[0]
                for row in dconn.execute(
                    "SELECT table_name FROM information_schema.columns WHERE table_schema='public' AND column_name='content_type'"
                ).fetchall()
            }
            assert {"uploads", "artifact_metadata", "pdf_reports"}.issubset(cols)

            # Verify ON DELETE RESTRICT prevents cascading deletion even for superuser
            with pytest.raises(ForeignKeyViolation):
                dconn.execute("DELETE FROM public.user_profiles WHERE user_id = 'u-del'")

        # Verify `authenticated` client role CANNOT DELETE from user_profiles
        rls_dsn = f"{base_no_db.replace('postgres@', f'{test_role}@')}/{db_name}"
        with psycopg.connect(rls_dsn) as rconn:
            with rconn.transaction():
                rconn.execute("SELECT set_config('app.test_auth_uid', 'u-del', true)")
                with pytest.raises(InsufficientPrivilege):
                    rconn.execute("DELETE FROM public.user_profiles WHERE user_id = 'u-del'")
    finally:
        with psycopg.connect(LOCAL_PG_SUPER_DSN, autocommit=True) as sconn:
            sconn.execute(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
            sconn.execute(f"DROP ROLE IF EXISTS {test_role}")


def test_recoverable_object_deletion_and_failed_write_compensation(tmp_path: Path):
    from backend.api.object_storage import drain_pending_object_deletions, safe_delete_object_or_enqueue

    fake_s3 = FakeR2Client()
    r2 = R2ObjectStorage(
        bucket_name="radilens-private",
        access_key_id="k",
        secret_access_key="s",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        client=fake_s3,
    )
    store = InMemoryStateStore()
    r2.put_bytes("users/alice/uploads/upl_1.png", b"png-bytes", content_type="image/png")

    # Simulate transient delete failure
    orig_delete = fake_s3.delete_object
    def _failing_delete(**kwargs):
        raise RuntimeError("R2 delete outage")
    fake_s3.delete_object = _failing_delete  # type: ignore[method-assign]

    deleted_now = safe_delete_object_or_enqueue(store, r2, "users/alice/uploads/upl_1.png", reason="upload_delete")
    assert deleted_now is False
    pending = store.list_pending_object_deletions()
    assert len(pending) == 1
    assert pending[0]["storage_key"] == "users/alice/uploads/upl_1.png"

    # Recovery succeeds when R2 comes back
    fake_s3.delete_object = orig_delete  # type: ignore[method-assign]
    resolved = drain_pending_object_deletions(store, r2)
    assert resolved == 1
    assert store.list_pending_object_deletions() == []
    assert ("radilens-private", "users/alice/uploads/upl_1.png") not in fake_s3.objects


def test_report_regeneration_preserves_previous_valid_report_on_failure(tmp_path: Path):
    priv, pub = _make_rsa_pair()
    cfg = EngineConfig(models_dir=tmp_path / "models", outputs_dir=tmp_path / "outputs")
    fake_s3 = FakeR2Client()
    r2 = R2ObjectStorage(
        bucket_name="radilens-private",
        access_key_id="k",
        secret_access_key="s",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        client=fake_s3,
    )
    store = InMemoryStateStore()
    store.ensure_user_profile(user_id="rev-1", email="rev@org.edu")
    store.grant_reviewer("rev-1", granted_by="system")

    app = create_app(
        pipeline=_SaaSTestPipeline(cfg),
        store=store,
        api_settings=ApiSettings(
            auth_mode="supabase",
            enable_local_operator_mode=False,
            supabase_url="https://demo.supabase.co",
            storage_provider="r2",
            r2_bucket_name="radilens-private",
            uploads_dir=tmp_path / "uploads",
            reports_dir=tmp_path / "reports",
        ),
        engine_config=cfg,
        storage=r2,
    )
    alice_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='alice', email='alice@org.edu')}"}
    rev_hdr = {"Authorization": f"Bearer {_mint_rs256_token(priv, kid='k1', sub='rev-1', email='rev@org.edu')}"}

    with TestClient(app) as client:
        app.state.jwks_client = _StaticJWKSClient(pub, kid="k1")
        up = client.post("/api/v1/uploads", headers=alice_hdr, files={"file": ("cxr.png", _png_bytes(), "image/png")}).json()
        client.post(
            f"/api/v1/operator/uploads/{up['upload_id']}/review",
            headers=rev_hdr,
            json={"decision": "approved", "expected_sha256": up["sha256"]},
        )
        sub = client.post("/api/v1/analyses", headers=alice_hdr, json={"upload_id": up["upload_id"], "mode": "quick"}).json()
        anl_id = sub["analysis_id"]
        assert _wait_job(client, anl_id, alice_hdr)["job_status"] == "completed"

        rep = client.post("/api/v1/reports", headers=alice_hdr, json={"analysis_id": anl_id}).json()
        rep_id = rep["report_id"]
        orig_rec = store.get_report("alice", rep_id)
        assert orig_rec is not None
        orig_key = str(orig_rec.file_path)

        # Simulate R2 put failure during report regeneration -> previous valid report MUST remain intact
        orig_put = fake_s3.put_object
        def _failing_put(**kwargs):
            raise RuntimeError("R2 write outage")
        fake_s3.put_object = _failing_put  # type: ignore[method-assign]
        retry_fail = client.post(f"/api/v1/reports/{rep_id}/retry", headers=alice_hdr)
        assert retry_fail.status_code == 502

        still_ready = store.get_report("alice", rep_id)
        assert still_ready is not None
        assert still_ready.report.status == "ready"
        assert str(still_ready.file_path) == orig_key
        dl = client.get(f"/api/v1/reports/{rep_id}/pdf", headers=alice_hdr)
        assert dl.status_code == 200
        assert dl.content.startswith(b"%PDF")

        # Now allow R2 put to succeed -> new versioned key is written and old key is cleaned up
        fake_s3.put_object = orig_put  # type: ignore[method-assign]
        retry_ok = client.post(f"/api/v1/reports/{rep_id}/retry", headers=alice_hdr)
        assert retry_ok.status_code == 200
        updated_rec = store.get_report("alice", rep_id)
        assert updated_rec is not None
        assert updated_rec.report.status == "ready"
        assert str(updated_rec.file_path) != orig_key
        assert ("radilens-private", orig_key) not in fake_s3.objects
        assert ("radilens-private", str(updated_rec.file_path)) in fake_s3.objects
