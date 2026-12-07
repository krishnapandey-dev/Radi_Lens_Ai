"""PostgreSQL-backed StateRepository compatible with Supabase PostgreSQL."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal
import uuid

import psycopg
from psycopg.errors import ForeignKeyViolation, UniqueViolation
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.api.schemas import (
    ActivityEventRecord,
    AnalysisJobResponse,
    ArtifactItem,
    JobStatus,
    NotificationRecord,
    PatientCreateRequest,
    PatientRecord,
    PatientUpdateRequest,
    ReportRecord,
    ReportStatus,
    ReviewStatus,
    SettingsState,
    SettingsUpdateRequest,
)
from backend.api.storage import (
    PatientConflictError,
    StoredArtifactRecord,
    StoredReportRecord,
    StoredUploadRecord,
    UploadConflictError,
)
from backend.schemas import AnalysisMode, AnalysisResponse, ModelId, XAITechnique


def _iso(val: Any) -> str:
    if isinstance(val, datetime):
        return val.astimezone(timezone.utc).isoformat()
    return str(val)


class PostgresStateStore:
    """Thread-safe, connection-pooled PostgreSQL repository enforcing explicit user ownership."""

    persistence_mode: Literal["in_memory_development_only", "postgresql"] = "postgresql"

    def __init__(self, dsn: str, *, api_prefix: str = "/api/v1") -> None:
        self._api_prefix = api_prefix
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=6,
            open=True,
            kwargs={"row_factory": dict_row, "autocommit": False},
        )

    def close(self) -> None:
        self._pool.close()

    def ensure_user_profile(self, *, user_id: str, email: str) -> None:
        display_default = "Research Operator" if user_id == "local-operator" else email.split("@")[0]
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.user_profiles (user_id, email, display_name)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id) DO UPDATE SET email = EXCLUDED.email
                    """,
                    (user_id, email, display_default),
                )
                conn.execute(
                    """
                    INSERT INTO public.user_preferences (user_id)
                    VALUES (%s)
                    ON CONFLICT (user_id) DO NOTHING
                    """,
                    (user_id,),
                )

    def get_user_profile(self, user_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM public.user_profiles WHERE user_id = %s",
                (user_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "user_id": row["user_id"],
                "email": row["email"],
                "display_name": row["display_name"],
                "institution": row["institution"],
                "research_role": row["research_role"],
                "onboarded_at": _iso(row["onboarded_at"]) if row["onboarded_at"] else None,
                "created_at": _iso(row["created_at"]),
                "updated_at": _iso(row["updated_at"]),
            }

    def complete_onboarding(
        self,
        user_id: str,
        *,
        display_name: str,
        institution: str,
        research_role: str,
    ) -> dict[str, Any]:
        with self._pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    """
                    UPDATE public.user_profiles
                    SET display_name = %s,
                        institution = %s,
                        research_role = %s,
                        onboarded_at = COALESCE(onboarded_at, now()),
                        updated_at = now()
                    WHERE user_id = %s
                    RETURNING *
                    """,
                    (display_name.strip(), institution.strip(), research_role.strip(), user_id),
                ).fetchone()
                if not row:
                    raise RuntimeError(f"User profile '{user_id}' missing during onboarding.")
                return {
                    "user_id": row["user_id"],
                    "email": row["email"],
                    "display_name": row["display_name"],
                    "institution": row["institution"],
                    "research_role": row["research_role"],
                    "onboarded_at": _iso(row["onboarded_at"]) if row["onboarded_at"] else None,
                    "created_at": _iso(row["created_at"]),
                    "updated_at": _iso(row["updated_at"]),
                }

    def is_authorized_reviewer(self, user_id: str) -> bool:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT active FROM public.authorized_reviewers WHERE user_id = %s",
                (user_id,),
            ).fetchone()
            return bool(row and row["active"])

    def grant_reviewer(self, user_id: str, *, granted_by: str, note: str | None = None) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.authorized_reviewers (user_id, granted_by, note, active)
                    VALUES (%s, %s, %s, true)
                    ON CONFLICT (user_id) DO UPDATE
                    SET active = true, granted_by = EXCLUDED.granted_by, note = EXCLUDED.note, granted_at = now()
                    """,
                    (user_id, granted_by, note),
                )

    def _row_to_upload(self, row: dict[str, Any]) -> StoredUploadRecord:
        return StoredUploadRecord(
            upload_id=row["upload_id"],
            user_id=row["user_id"],
            original_filename=row["original_filename"],
            stored_path=Path(row["storage_key"]),
            storage_provider=row["storage_provider"],
            detected_format=row["detected_format"],
            width=int(row["width"]),
            height=int(row["height"]),
            size_bytes=int(row["size_bytes"]),
            sha256=row["sha256"],
            content_type=row.get("content_type") or "application/octet-stream",
            review_status=row.get("decision") or row.get("validation_status") or "pending_review",
            reviewed_sha256=row.get("expected_sha256") or row.get("validated_sha256"),
            reviewer_note=row.get("review_note") or row.get("validation_message"),
            validation_source=(
                "human_reviewer"
                if row.get("decision")
                else (row.get("validation_source") or "pending")
            ),
            validation_method=row.get("validation_method"),
            validation_policy_version=row.get("validation_policy_version"),
            created_at=_iso(row["created_at"]),
        )

    def save_upload(self, user_id: str, record: StoredUploadRecord) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.uploads
                        (upload_id, user_id, original_filename, storage_provider, storage_key, content_type, detected_format, width, height, size_bytes, sha256,
                         validation_status, validation_source, validation_method, validation_policy_version, validated_sha256, validation_message)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record.upload_id,
                        user_id,
                        record.original_filename,
                        record.storage_provider,
                        str(record.stored_path),
                        record.content_type,
                        record.detected_format,
                        record.width,
                        record.height,
                        record.size_bytes,
                        record.sha256,
                        record.review_status,
                        record.validation_source,
                        record.validation_method,
                        record.validation_policy_version,
                        record.reviewed_sha256,
                        record.reviewer_note,
                    ),
                )

    def get_upload(self, user_id: str, upload_id: str) -> StoredUploadRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT u.*, r.decision, r.expected_sha256, r.note AS review_note
                FROM public.uploads u
                LEFT JOIN LATERAL (
                    SELECT decision, expected_sha256, note
                    FROM public.image_reviews ir
                    WHERE ir.upload_id = u.upload_id
                    ORDER BY ir.reviewed_at DESC
                    LIMIT 1
                ) r ON true
                WHERE u.user_id = %s AND u.upload_id = %s
                """,
                (user_id, upload_id),
            ).fetchone()
            return self._row_to_upload(row) if row else None

    def list_uploads(self, user_id: str) -> list[StoredUploadRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT u.*, r.decision, r.expected_sha256, r.note AS review_note
                FROM public.uploads u
                LEFT JOIN LATERAL (
                    SELECT decision, expected_sha256, note
                    FROM public.image_reviews ir
                    WHERE ir.upload_id = u.upload_id
                    ORDER BY ir.reviewed_at DESC
                    LIMIT 1
                ) r ON true
                WHERE u.user_id = %s
                ORDER BY u.created_at DESC
                """,
                (user_id,),
            ).fetchall()
            return [self._row_to_upload(r) for r in rows]

    def list_pending_uploads_for_review(self, *, limit: int = 50) -> list[StoredUploadRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT u.*, r.decision, r.expected_sha256, r.note AS review_note
                FROM public.uploads u
                LEFT JOIN LATERAL (
                    SELECT decision, expected_sha256, note
                    FROM public.image_reviews ir
                    WHERE ir.upload_id = u.upload_id
                    ORDER BY ir.reviewed_at DESC
                    LIMIT 1
                ) r ON true
                WHERE r.decision IS NULL
                ORDER BY u.created_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_upload(r) for r in rows]

    def get_pending_upload_for_review(self, upload_id: str) -> StoredUploadRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT u.*, r.decision, r.expected_sha256, r.note AS review_note
                FROM public.uploads u
                LEFT JOIN LATERAL (
                    SELECT decision, expected_sha256, note
                    FROM public.image_reviews ir
                    WHERE ir.upload_id = u.upload_id
                    ORDER BY ir.reviewed_at DESC
                    LIMIT 1
                ) r ON true
                WHERE u.upload_id = %s AND r.decision IS NULL
                """,
                (upload_id,),
            ).fetchone()
            return self._row_to_upload(row) if row else None

    def delete_upload(self, user_id: str, upload_id: str) -> StoredUploadRecord | None:
        existing = self.get_upload(user_id, upload_id)
        if existing is None:
            return None
        with self._pool.connection() as conn:
            try:
                with conn.transaction():
                    res = conn.execute(
                        "DELETE FROM public.uploads WHERE user_id = %s AND upload_id = %s",
                        (user_id, upload_id),
                    )
                    if (res.rowcount or 0) == 0:
                        return None
                    self._insert_activity(
                        conn, user_id, event="Deleted unlinked upload", context=upload_id, status="Completed"
                    )
                    return existing
            except ForeignKeyViolation as exc:
                raise UploadConflictError(
                    f"Cannot delete upload '{upload_id}' referenced by existing analysis jobs."
                ) from exc

    def get_storage_totals(self, user_id: str) -> tuple[int, int]:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT
                  COALESCE((SELECT SUM(size_bytes) FROM public.uploads WHERE user_id = %s), 0)
                  + COALESCE((SELECT SUM(size_bytes) FROM public.artifact_metadata WHERE user_id = %s), 0)
                  + COALESCE((SELECT SUM(size_bytes) FROM public.pdf_reports WHERE user_id = %s AND status = 'ready'), 0) AS user_total,
                  COALESCE((SELECT SUM(size_bytes) FROM public.uploads), 0)
                  + COALESCE((SELECT SUM(size_bytes) FROM public.artifact_metadata), 0)
                  + COALESCE((SELECT SUM(size_bytes) FROM public.pdf_reports WHERE status = 'ready'), 0) AS global_total
                """,
                (user_id, user_id, user_id),
            ).fetchone()
            assert row is not None
            return int(row["user_total"]), int(row["global_total"])

    def set_upload_review(
        self,
        upload_id: str,
        *,
        reviewer_user_id: str,
        decision: ReviewStatus,
        expected_sha256: str,
        note: str | None,
    ) -> StoredUploadRecord | None:
        with self._pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    "SELECT user_id, sha256 FROM public.uploads WHERE upload_id = %s FOR UPDATE",
                    (upload_id,),
                ).fetchone()
                if not row:
                    return None
                if row["sha256"] != expected_sha256:
                    raise ValueError("Uploaded image SHA-256 digest does not match expected_sha256.")
                review_id = f"rev_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO public.image_reviews
                        (review_id, upload_id, owner_user_id, reviewer_user_id, decision, expected_sha256, note)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        review_id,
                        upload_id,
                        row["user_id"],
                        reviewer_user_id,
                        decision,
                        expected_sha256,
                        note,
                    ),
                )
                self._insert_activity(
                    conn,
                    row["user_id"],
                    event=f"Upload review recorded ({decision} by {reviewer_user_id})",
                    context=upload_id,
                    status="Verified" if decision == "approved" else "Failed",
                )
            return self.get_upload(row["user_id"], upload_id)

    def _row_to_job(self, row: dict[str, Any]) -> AnalysisJobResponse:
        res_payload = row.get("result_payload")
        parsed_result = (
            AnalysisResponse.model_validate(res_payload) if res_payload is not None else None
        )
        return AnalysisJobResponse(
            analysis_id=row["analysis_id"],
            upload_id=row["upload_id"],
            patient_id=row["patient_id"],
            job_status=row["job_status"],
            submitted_at=_iso(row["submitted_at"]),
            started_at=_iso(row["started_at"]) if row["started_at"] else None,
            completed_at=_iso(row["completed_at"]) if row["completed_at"] else None,
            progress_pct=int(row.get("progress_pct") or 0),
            progress_stage=row.get("progress_stage"),
            models_completed=int(row.get("models_completed") or 0),
            models_total=int(row.get("models_total") or 0),
            explanations_completed=int(row.get("explanations_completed") or 0),
            explanations_total=int(row.get("explanations_total") or 0),
            request_config=row["request_config"] or {},
            error=row["error"],
            result=parsed_result,
        )

    def create_job(self, user_id: str, job: AnalysisJobResponse) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.analysis_jobs
                        (analysis_id, user_id, upload_id, patient_id, job_status, submitted_at,
                         progress_pct, progress_stage, models_completed, models_total,
                         explanations_completed, explanations_total, request_config, error)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        job.analysis_id,
                        user_id,
                        job.upload_id,
                        job.patient_id,
                        job.job_status,
                        job.submitted_at,
                        job.progress_pct,
                        job.progress_stage,
                        job.models_completed,
                        job.models_total,
                        job.explanations_completed,
                        job.explanations_total,
                        json.dumps(job.request_config),
                        job.error,
                    ),
                )

    def get_job(self, user_id: str, analysis_id: str) -> AnalysisJobResponse | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT j.*, ar.result_payload
                FROM public.analysis_jobs j
                LEFT JOIN public.analysis_results ar
                  ON ar.analysis_id = j.analysis_id AND ar.user_id = j.user_id
                WHERE j.user_id = %s AND j.analysis_id = %s
                """,
                (user_id, analysis_id),
            ).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, user_id: str) -> list[AnalysisJobResponse]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT j.*, ar.result_payload
                FROM public.analysis_jobs j
                LEFT JOIN public.analysis_results ar
                  ON ar.analysis_id = j.analysis_id AND ar.user_id = j.user_id
                WHERE j.user_id = %s
                ORDER BY j.submitted_at DESC
                """,
                (user_id,),
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def update_job(
        self,
        user_id: str,
        analysis_id: str,
        *,
        job_status: JobStatus | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        error: str | None = None,
        result: AnalysisResponse | None = None,
        progress_pct: int | None = None,
        progress_stage: str | None = None,
        models_completed: int | None = None,
        models_total: int | None = None,
        explanations_completed: int | None = None,
        explanations_total: int | None = None,
    ) -> AnalysisJobResponse | None:
        with self._pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    """
                    UPDATE public.analysis_jobs
                    SET job_status = COALESCE(%s, job_status),
                        started_at = COALESCE(%s::timestamptz, started_at),
                        completed_at = COALESCE(%s::timestamptz, completed_at),
                        error = COALESCE(%s, error),
                        progress_pct = COALESCE(%s, progress_pct),
                        progress_stage = COALESCE(%s, progress_stage),
                        models_completed = COALESCE(%s, models_completed),
                        models_total = COALESCE(%s, models_total),
                        explanations_completed = COALESCE(%s, explanations_completed),
                        explanations_total = COALESCE(%s, explanations_total)
                    WHERE user_id = %s AND analysis_id = %s
                    RETURNING analysis_id
                    """,
                    (
                        job_status,
                        started_at,
                        completed_at,
                        error,
                        progress_pct,
                        progress_stage,
                        models_completed,
                        models_total,
                        explanations_completed,
                        explanations_total,
                        user_id,
                        analysis_id,
                    ),
                ).fetchone()
                if not row:
                    return None
                if result is not None:
                    conn.execute(
                        """
                        INSERT INTO public.analysis_results (analysis_id, user_id, status, result_payload)
                        VALUES (%s, %s, %s, %s::jsonb)
                        ON CONFLICT (analysis_id) DO UPDATE
                        SET status = EXCLUDED.status, result_payload = EXCLUDED.result_payload
                        """,
                        (
                            analysis_id,
                            user_id,
                            result.status,
                            result.model_dump_json(),
                        ),
                    )
            return self.get_job(user_id, analysis_id)

    def reconcile_interrupted_jobs(self) -> int:
        with self._pool.connection() as conn:
            with conn.transaction():
                res = conn.execute(
                    """
                    UPDATE public.analysis_jobs
                    SET job_status = 'failed',
                        completed_at = now(),
                        error = COALESCE(error, 'Analysis interrupted by server restart before completion.')
                    WHERE job_status IN ('queued', 'running')
                    """
                )
                return res.rowcount or 0

    def _row_to_artifact(self, row: dict[str, Any]) -> StoredArtifactRecord:
        anl_id = row["analysis_id"]
        art_id = row["artifact_id"]
        return StoredArtifactRecord(
            item=ArtifactItem(
                artifact_id=art_id,
                analysis_id=anl_id,
                kind=row["kind"],
                label=row["label"],
                model_id=row["model_id"],
                technique=row["technique"],
                target_class=row["target_class"],
                media_type=row["media_type"],
                url=f"{self._api_prefix}/analyses/{anl_id}/artifacts/{art_id}",
            ),
            file_path=Path(row["storage_key"]),
            storage_provider=row["storage_provider"],
            size_bytes=int(row["size_bytes"]),
        )

    def save_artifacts(self, user_id: str, analysis_id: str, records: list[StoredArtifactRecord]) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    "DELETE FROM public.artifact_metadata WHERE user_id = %s AND analysis_id = %s",
                    (user_id, analysis_id),
                )
                for rec in records:
                    sz = rec.size_bytes or (rec.file_path.stat().st_size if rec.file_path.is_file() else 0)
                    conn.execute(
                        """
                        INSERT INTO public.artifact_metadata
                            (artifact_id, analysis_id, user_id, kind, label, model_id, technique, target_class, media_type, content_type, storage_provider, storage_key, size_bytes)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            rec.item.artifact_id,
                            analysis_id,
                            user_id,
                            rec.item.kind,
                            rec.item.label,
                            rec.item.model_id,
                            rec.item.technique,
                            rec.item.target_class,
                            rec.item.media_type,
                            rec.item.media_type,
                            rec.storage_provider,
                            str(rec.file_path),
                            sz,
                        ),
                    )

    def get_artifacts(self, user_id: str, analysis_id: str) -> list[StoredArtifactRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM public.artifact_metadata WHERE user_id = %s AND analysis_id = %s ORDER BY created_at ASC",
                (user_id, analysis_id),
            ).fetchall()
            return [self._row_to_artifact(r) for r in rows]

    def list_artifacts_for_user(self, user_id: str) -> list[StoredArtifactRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM public.artifact_metadata WHERE user_id = %s ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
            return [self._row_to_artifact(r) for r in rows]

    def get_artifact(self, user_id: str, analysis_id: str, artifact_id: str) -> StoredArtifactRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM public.artifact_metadata WHERE user_id = %s AND analysis_id = %s AND artifact_id = %s",
                (user_id, analysis_id, artifact_id),
            ).fetchone()
            return self._row_to_artifact(row) if row else None

    def _row_to_patient(self, row: dict[str, Any]) -> PatientRecord:
        return PatientRecord(
            patient_id=row["patient_id"],
            full_name=row.get("full_name"),
            age_years=row.get("age_years"),
            gender=row.get("gender"),
            age_band=row["age_band"],
            sex=row["sex"],
            cohort=row["cohort"],
            notes=row["notes"],
            status=row["status"],
            created_at=_iso(row["created_at"]),
            updated_at=_iso(row["updated_at"]),
            analysis_count=int(row.get("analysis_count") or 0),
        )

    def create_patient(self, user_id: str, payload: PatientCreateRequest) -> PatientRecord:
        pid = (payload.patient_id or f"PT-{int(uuid.uuid4().int % 900000) + 100000}").upper()
        with self._pool.connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO public.patients (user_id, patient_id, full_name, age_years, gender, age_band, sex, cohort, notes, status)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            user_id,
                            pid,
                            payload.full_name,
                            payload.age_years,
                            payload.gender,
                            payload.age_band,
                            payload.sex,
                            payload.cohort,
                            payload.notes,
                            payload.status,
                        ),
                    )
                    display_label = (payload.full_name or "").strip() or pid
                    self._insert_activity(
                        conn, user_id, event="Created patient record", context=pid, status="Saved"
                    )
                    self._insert_notification(
                        conn,
                        user_id,
                        kind="patient",
                        title=f"Patient Added — {display_label}",
                        message=f"Patient record for {display_label} ({pid}) registered.",
                        related_id=pid,
                        link_to=f"/patients/{pid}",
                    )
            except UniqueViolation as exc:
                raise PatientConflictError(
                    f"Patient identifier '{pid}' already exists in your workspace."
                ) from exc
        rec = self.get_patient(user_id, pid)
        assert rec is not None
        return rec

    def get_patient(self, user_id: str, patient_id: str) -> PatientRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM public.analysis_jobs j WHERE j.user_id = p.user_id AND j.patient_id = p.patient_id) AS analysis_count
                FROM public.patients p
                WHERE p.user_id = %s AND p.patient_id = %s
                """,
                (user_id, patient_id.upper()),
            ).fetchone()
            return self._row_to_patient(row) if row else None

    def list_patients(self, user_id: str) -> list[PatientRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM public.analysis_jobs j WHERE j.user_id = p.user_id AND j.patient_id = p.patient_id) AS analysis_count
                FROM public.patients p
                WHERE p.user_id = %s
                """,
                (user_id,),
            ).fetchall()
            return [self._row_to_patient(r) for r in rows]

    def update_patient(self, user_id: str, patient_id: str, patch: PatientUpdateRequest) -> PatientRecord | None:
        pid = patient_id.upper()
        with self._pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    """
                    UPDATE public.patients
                    SET full_name = COALESCE(%s, full_name),
                        age_years = COALESCE(%s, age_years),
                        gender = COALESCE(%s, gender),
                        age_band = COALESCE(%s, age_band),
                        sex = COALESCE(%s, sex),
                        cohort = COALESCE(%s, cohort),
                        notes = COALESCE(%s, notes),
                        status = COALESCE(%s, status),
                        updated_at = now()
                    WHERE user_id = %s AND patient_id = %s
                    RETURNING status
                    """,
                    (
                        patch.full_name,
                        patch.age_years,
                        patch.gender,
                        patch.age_band,
                        patch.sex,
                        patch.cohort,
                        patch.notes,
                        patch.status,
                        user_id,
                        pid,
                    ),
                ).fetchone()
                if not row:
                    return None
                self._insert_activity(
                    conn, user_id, event=f"Updated patient record ({row['status']})", context=pid, status="Saved"
                )
        return self.get_patient(user_id, pid)

    def delete_patient(self, user_id: str, patient_id: str) -> bool:
        pid = patient_id.upper()
        with self._pool.connection() as conn:
            try:
                with conn.transaction():
                    res = conn.execute(
                        "DELETE FROM public.patients WHERE user_id = %s AND patient_id = %s",
                        (user_id, pid),
                    )
                    if (res.rowcount or 0) == 0:
                        return False
                    self._insert_activity(
                        conn, user_id, event="Deleted unlinked patient record", context=pid, status="Completed"
                    )
                    return True
            except ForeignKeyViolation as exc:
                raise PatientConflictError(
                    f"Cannot delete patient '{pid}' with linked analysis records; archive the record instead."
                ) from exc

    def _row_to_report(self, row: dict[str, Any]) -> StoredReportRecord:
        rid = row["report_id"]
        return StoredReportRecord(
            report=ReportRecord(
                report_id=rid,
                analysis_id=row["analysis_id"],
                patient_id=row["patient_id"],
                status=row["status"],
                created_at=_iso(row["created_at"]),
                updated_at=_iso(row["updated_at"]),
                error=row["error"],
                pdf_url=f"{self._api_prefix}/reports/{rid}/pdf",
            ),
            file_path=Path(row["storage_key"]),
            user_id=row["user_id"],
            storage_provider=row["storage_provider"],
            size_bytes=int(row["size_bytes"]),
        )

    def save_report(self, user_id: str, record: StoredReportRecord) -> None:
        sz = record.size_bytes or (record.file_path.stat().st_size if record.file_path.is_file() else 0)
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.pdf_reports
                        (report_id, analysis_id, user_id, patient_id, status, storage_provider, storage_key, content_type, size_bytes, error)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record.report.report_id,
                        record.report.analysis_id,
                        user_id,
                        record.report.patient_id,
                        record.report.status,
                        record.storage_provider,
                        str(record.file_path),
                        "application/pdf",
                        sz,
                        record.report.error,
                    ),
                )

    def get_report(self, user_id: str, report_id: str) -> StoredReportRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM public.pdf_reports WHERE user_id = %s AND report_id = %s",
                (user_id, report_id),
            ).fetchone()
            return self._row_to_report(row) if row else None

    def find_ready_report_for_analysis(self, user_id: str, analysis_id: str) -> StoredReportRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM public.pdf_reports WHERE user_id = %s AND analysis_id = %s AND status = 'ready' ORDER BY updated_at DESC LIMIT 1",
                (user_id, analysis_id),
            ).fetchone()
            return self._row_to_report(row) if row else None

    def list_reports(self, user_id: str) -> list[StoredReportRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM public.pdf_reports WHERE user_id = %s ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
            return [self._row_to_report(r) for r in rows]

    def update_report(
        self,
        user_id: str,
        report_id: str,
        *,
        status: ReportStatus | None = None,
        error: str | None = None,
        file_path: Path | None = None,
        size_bytes: int | None = None,
    ) -> StoredReportRecord | None:
        sz = size_bytes if size_bytes is not None else (
            file_path.stat().st_size if file_path and file_path.is_file() else None
        )
        with self._pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    """
                    UPDATE public.pdf_reports
                    SET status = COALESCE(%s, status),
                        error = %s,
                        storage_key = COALESCE(%s, storage_key),
                        content_type = 'application/pdf',
                        size_bytes = COALESCE(%s, size_bytes),
                        updated_at = now()
                    WHERE user_id = %s AND report_id = %s
                    RETURNING *
                    """,
                    (
                        status,
                        error,
                        str(file_path) if file_path else None,
                        sz,
                        user_id,
                        report_id,
                    ),
                ).fetchone()
                return self._row_to_report(row) if row else None

    def delete_report(self, user_id: str, report_id: str) -> StoredReportRecord | None:
        with self._pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    "DELETE FROM public.pdf_reports WHERE user_id = %s AND report_id = %s RETURNING *",
                    (user_id, report_id),
                ).fetchone()
                return self._row_to_report(row) if row else None

    def _insert_notification(
        self,
        conn: psycopg.Connection,
        user_id: str,
        *,
        kind: str,
        title: str,
        message: str,
        related_id: str | None = None,
        link_to: str | None = None,
    ) -> NotificationRecord:
        nid = f"ntf_{uuid.uuid4().hex[:12]}"
        row = conn.execute(
            """
            INSERT INTO public.notifications (notification_id, user_id, kind, title, message, related_id, link_to)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (nid, user_id, kind, title, message, related_id, link_to),
        ).fetchone()
        assert row is not None
        return NotificationRecord(
            notification_id=row["notification_id"],
            kind=row["kind"],
            title=row["title"],
            message=row["message"],
            timestamp=_iso(row["timestamp"]),
            read=bool(row["read"]),
            related_id=row["related_id"],
            link_to=row["link_to"],
        )

    def add_notification(
        self,
        user_id: str,
        *,
        kind: Literal["completed", "partial", "failed", "report", "patient"],
        title: str,
        message: str,
        related_id: str | None = None,
        link_to: str | None = None,
    ) -> NotificationRecord:
        with self._pool.connection() as conn:
            with conn.transaction():
                return self._insert_notification(
                    conn, user_id, kind=kind, title=title, message=message, related_id=related_id, link_to=link_to
                )

    def list_notifications(self, user_id: str) -> list[NotificationRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM public.notifications WHERE user_id = %s ORDER BY timestamp DESC",
                (user_id,),
            ).fetchall()
            return [
                NotificationRecord(
                    notification_id=r["notification_id"],
                    kind=r["kind"],
                    title=r["title"],
                    message=r["message"],
                    timestamp=_iso(r["timestamp"]),
                    read=bool(r["read"]),
                    related_id=r["related_id"],
                    link_to=r["link_to"],
                )
                for r in rows
            ]

    def enqueue_object_deletion(self, storage_key: str, *, reason: str, last_error: str | None = None) -> str:
        deletion_id = f"del_{uuid.uuid4().hex[:12]}"
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.pending_object_deletions (deletion_id, storage_key, reason, last_error)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (deletion_id, storage_key, reason, last_error),
                )
        return deletion_id

    def list_pending_object_deletions(self, *, limit: int = 25) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT deletion_id, storage_key, reason, attempts, last_error
                FROM public.pending_object_deletions
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_object_deletion_resolved(self, deletion_id: str) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute("DELETE FROM public.pending_object_deletions WHERE deletion_id = %s", (deletion_id,))

    def record_object_deletion_attempt(self, deletion_id: str, *, error: str) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    UPDATE public.pending_object_deletions
                    SET attempts = attempts + 1,
                        last_error = %s,
                        last_attempt_at = now()
                    WHERE deletion_id = %s
                    """,
                    (error, deletion_id),
                )

    def set_notification_read(self, user_id: str, notification_id: str, read: bool) -> NotificationRecord | None:
        with self._pool.connection() as conn:
            with conn.transaction():
                r = conn.execute(
                    """
                    UPDATE public.notifications
                    SET read = %s
                    WHERE user_id = %s AND notification_id = %s
                    RETURNING *
                    """,
                    (read, user_id, notification_id),
                ).fetchone()
                if not r:
                    return None
                return NotificationRecord(
                    notification_id=r["notification_id"],
                    kind=r["kind"],
                    title=r["title"],
                    message=r["message"],
                    timestamp=_iso(r["timestamp"]),
                    read=bool(r["read"]),
                    related_id=r["related_id"],
                    link_to=r["link_to"],
                )

    def mark_all_notifications_read(self, user_id: str) -> int:
        with self._pool.connection() as conn:
            with conn.transaction():
                res = conn.execute(
                    "UPDATE public.notifications SET read = true WHERE user_id = %s AND read = false",
                    (user_id,),
                )
                return res.rowcount or 0

    def get_settings(self, user_id: str) -> SettingsState:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT p.display_name, p.email, p.institution, p.research_role,
                       s.default_mode, s.preferred_model, s.default_xai,
                       s.notify_analysis_complete, s.notify_disagreement, s.notify_report_ready
                FROM public.user_profiles p
                JOIN public.user_preferences s ON s.user_id = p.user_id
                WHERE p.user_id = %s
                """,
                (user_id,),
            ).fetchone()
            if not row:
                return SettingsState(
                    display_name="Research User",
                    email=f"{user_id}@users.radilens.local",
                    institution="Clinical Imaging Research Lab",
                    research_role="Radiology AI Investigator",
                    default_mode=AnalysisMode.COMPARATIVE,
                    preferred_model=ModelId.DENSENET121,
                    default_xai=XAITechnique.GRADCAM,
                    notify_analysis_complete=True,
                    notify_disagreement=True,
                    notify_report_ready=True,
                )
            return SettingsState(
                display_name=row["display_name"],
                email=row["email"],
                institution=row["institution"],
                research_role=row["research_role"],
                default_mode=AnalysisMode(row["default_mode"]),
                preferred_model=ModelId(row["preferred_model"]),
                default_xai=XAITechnique(row["default_xai"]),
                notify_analysis_complete=bool(row["notify_analysis_complete"]),
                notify_disagreement=bool(row["notify_disagreement"]),
                notify_report_ready=bool(row["notify_report_ready"]),
            )

    def update_settings(self, user_id: str, patch: SettingsUpdateRequest) -> SettingsState:
        current = self.get_settings(user_id)
        merged = current.model_dump()
        merged.update(patch.model_dump(exclude_none=True))
        validated = SettingsState.model_validate(merged)

        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    UPDATE public.user_profiles
                    SET display_name = %s,
                        institution = %s,
                        research_role = %s,
                        updated_at = now()
                    WHERE user_id = %s
                    """,
                    (validated.display_name, validated.institution, validated.research_role, user_id),
                )
                conn.execute(
                    """
                    UPDATE public.user_preferences
                    SET default_mode = %s,
                        preferred_model = %s,
                        default_xai = %s,
                        notify_analysis_complete = %s,
                        notify_disagreement = %s,
                        notify_report_ready = %s,
                        updated_at = now()
                    WHERE user_id = %s
                    """,
                    (
                        validated.default_mode.value,
                        validated.preferred_model.value,
                        validated.default_xai.value,
                        validated.notify_analysis_complete,
                        validated.notify_disagreement,
                        validated.notify_report_ready,
                        user_id,
                    ),
                )
                self._insert_activity(
                    conn,
                    user_id,
                    event="Updated workspace settings and defaults",
                    context=f"mode={validated.default_mode.value}, model={validated.preferred_model.value}, xai={validated.default_xai.value}",
                    status="Saved",
                )
        return self.get_settings(user_id)

    def _insert_activity(
        self,
        conn: psycopg.Connection,
        user_id: str,
        *,
        event: str,
        context: str,
        status: Literal["Completed", "Saved", "Verified", "Failed"],
    ) -> ActivityEventRecord:
        eid = f"act_{uuid.uuid4().hex[:10]}"
        row = conn.execute(
            """
            INSERT INTO public.activity_history (event_id, user_id, event, context, status)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING *
            """,
            (eid, user_id, event, context, status),
        ).fetchone()
        assert row is not None
        return ActivityEventRecord(
            event_id=row["event_id"],
            timestamp_utc=_iso(row["timestamp_utc"]),
            event=row["event"],
            context=row["context"],
            status=row["status"],
        )

    def add_activity(
        self,
        user_id: str,
        *,
        event: str,
        context: str,
        status: Literal["Completed", "Saved", "Verified", "Failed"],
    ) -> ActivityEventRecord:
        with self._pool.connection() as conn:
            with conn.transaction():
                return self._insert_activity(conn, user_id, event=event, context=context, status=status)

    def list_activity(self, user_id: str) -> list[ActivityEventRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM public.activity_history WHERE user_id = %s ORDER BY timestamp_utc DESC",
                (user_id,),
            ).fetchall()
            return [
                ActivityEventRecord(
                    event_id=r["event_id"],
                    timestamp_utc=_iso(r["timestamp_utc"]),
                    event=r["event"],
                    context=r["context"],
                    status=r["status"],
                )
                for r in rows
            ]

    def enqueue_object_deletion(self, storage_key: str, *, reason: str, last_error: str | None = None) -> str:
        deletion_id = f"del_{uuid.uuid4().hex[:12]}"
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO public.pending_object_deletions (deletion_id, storage_key, reason, last_error)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (deletion_id, storage_key, reason, last_error),
                )
        return deletion_id

    def list_pending_object_deletions(self, *, limit: int = 25) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT deletion_id, storage_key, reason, attempts, last_error
                FROM public.pending_object_deletions
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_object_deletion_resolved(self, deletion_id: str) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute("DELETE FROM public.pending_object_deletions WHERE deletion_id = %s", (deletion_id,))

    def record_object_deletion_attempt(self, deletion_id: str, *, error: str) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    UPDATE public.pending_object_deletions
                    SET attempts = attempts + 1,
                        last_error = %s,
                        last_attempt_at = now()
                    WHERE deletion_id = %s
                    """,
                    (error, deletion_id),
                )
