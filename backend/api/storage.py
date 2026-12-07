"""Replaceable StateRepository interface and development-only owner-scoped InMemoryStateStore."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
import uuid
from typing import Any, Literal, Protocol

from backend.api.schemas import (
    ActivityEventRecord,
    AnalysisJobResponse,
    ArtifactItem,
    JobStatus,
    NotificationRecord,
    PatientCreateRequest,
    PatientRecord,
    PatientUpdateRequest,
    PublicUploadResponse,
    ReportRecord,
    ReportStatus,
    ReviewStatus,
    SettingsState,
    SettingsUpdateRequest,
)
from backend.schemas import AnalysisMode, AnalysisResponse, ModelId, XAITechnique


class PatientConflictError(ValueError):
    """Raised when creating a duplicate patient or deleting a patient with linked analyses."""


class UploadConflictError(ValueError):
    """Raised when deleting an upload that is referenced by an analysis job."""


@dataclass
class StoredUploadRecord:
    upload_id: str
    user_id: str
    original_filename: str
    stored_path: Path
    detected_format: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    content_type: str = "application/octet-stream"
    storage_provider: Literal["local", "r2"] = "local"
    review_status: ReviewStatus = "pending_review"
    reviewed_sha256: str | None = None
    reviewer_note: str | None = None
    validation_source: Literal["auto_policy", "human_reviewer", "pending"] = "pending"
    validation_method: str | None = None
    validation_policy_version: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def storage_key(self) -> str:
        return str(self.stored_path)

    def to_public(self, api_prefix: str) -> PublicUploadResponse:
        return PublicUploadResponse(
            upload_id=self.upload_id,
            original_filename=self.original_filename,
            detected_format=self.detected_format,
            width=self.width,
            height=self.height,
            size_bytes=self.size_bytes,
            sha256=self.sha256,
            review_status=self.review_status,
            reviewed_sha256=self.reviewed_sha256,
            reviewer_note=self.reviewer_note,
            validation_source=self.validation_source,
            validation_method=self.validation_method,
            validation_policy_version=self.validation_policy_version,
            created_at=self.created_at,
            image_url=f"{api_prefix}/uploads/{self.upload_id}/image",
        )


@dataclass
class StoredArtifactRecord:
    item: ArtifactItem
    file_path: Path
    storage_provider: Literal["local", "r2"] = "local"
    size_bytes: int = 0


@dataclass
class _StoredPatient:
    user_id: str
    patient_id: str
    age_band: str
    sex: Literal["F", "M", "Unspecified"]
    cohort: str | None
    notes: str
    status: Literal["Active", "Archived"]
    created_at: str
    updated_at: str
    full_name: str | None = None
    age_years: int | None = None
    gender: Literal["Female", "Male", "Other", "Unspecified"] | None = None


@dataclass
class StoredReportRecord:
    report: ReportRecord
    file_path: Path
    user_id: str = ""
    storage_provider: Literal["local", "r2"] = "local"
    size_bytes: int = 0


class StateRepository(Protocol):
    """Owner-scoped storage interface implemented by PostgresStateStore and InMemoryStateStore."""

    persistence_mode: Literal["in_memory_development_only", "postgresql"]

    def close(self) -> None: ...
    def ensure_user_profile(self, *, user_id: str, email: str) -> None: ...
    def get_user_profile(self, user_id: str) -> dict[str, Any] | None: ...
    def complete_onboarding(
        self,
        user_id: str,
        *,
        display_name: str,
        institution: str,
        research_role: str,
    ) -> dict[str, Any]: ...
    def is_authorized_reviewer(self, user_id: str) -> bool: ...
    def grant_reviewer(self, user_id: str, *, granted_by: str, note: str | None = None) -> None: ...

    def save_upload(self, user_id: str, record: StoredUploadRecord) -> None: ...
    def get_upload(self, user_id: str, upload_id: str) -> StoredUploadRecord | None: ...
    def list_uploads(self, user_id: str) -> list[StoredUploadRecord]: ...
    def delete_upload(self, user_id: str, upload_id: str) -> StoredUploadRecord | None: ...
    def list_pending_uploads_for_review(self, *, limit: int = 50) -> list[StoredUploadRecord]: ...
    def get_pending_upload_for_review(self, upload_id: str) -> StoredUploadRecord | None: ...
    def get_storage_totals(self, user_id: str) -> tuple[int, int]: ...
    def set_upload_review(
        self,
        upload_id: str,
        *,
        reviewer_user_id: str,
        decision: ReviewStatus,
        expected_sha256: str,
        note: str | None,
    ) -> StoredUploadRecord | None: ...

    def create_job(self, user_id: str, job: AnalysisJobResponse) -> None: ...
    def get_job(self, user_id: str, analysis_id: str) -> AnalysisJobResponse | None: ...
    def list_jobs(self, user_id: str) -> list[AnalysisJobResponse]: ...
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
    ) -> AnalysisJobResponse | None: ...
    def reconcile_interrupted_jobs(self) -> int: ...

    def save_artifacts(self, user_id: str, analysis_id: str, records: list[StoredArtifactRecord]) -> None: ...
    def get_artifacts(self, user_id: str, analysis_id: str) -> list[StoredArtifactRecord]: ...
    def list_artifacts_for_user(self, user_id: str) -> list[StoredArtifactRecord]: ...
    def get_artifact(self, user_id: str, analysis_id: str, artifact_id: str) -> StoredArtifactRecord | None: ...

    def create_patient(self, user_id: str, payload: PatientCreateRequest) -> PatientRecord: ...
    def get_patient(self, user_id: str, patient_id: str) -> PatientRecord | None: ...
    def list_patients(self, user_id: str) -> list[PatientRecord]: ...
    def update_patient(self, user_id: str, patient_id: str, patch: PatientUpdateRequest) -> PatientRecord | None: ...
    def delete_patient(self, user_id: str, patient_id: str) -> bool: ...

    def save_report(self, user_id: str, record: StoredReportRecord) -> None: ...
    def get_report(self, user_id: str, report_id: str) -> StoredReportRecord | None: ...
    def find_ready_report_for_analysis(self, user_id: str, analysis_id: str) -> StoredReportRecord | None: ...
    def list_reports(self, user_id: str) -> list[StoredReportRecord]: ...
    def update_report(
        self,
        user_id: str,
        report_id: str,
        *,
        status: ReportStatus | None = None,
        error: str | None = None,
        file_path: Path | None = None,
        size_bytes: int | None = None,
    ) -> StoredReportRecord | None: ...
    def delete_report(self, user_id: str, report_id: str) -> StoredReportRecord | None: ...

    def add_notification(
        self,
        user_id: str,
        *,
        kind: Literal["completed", "partial", "failed", "report", "patient"],
        title: str,
        message: str,
        related_id: str | None = None,
        link_to: str | None = None,
    ) -> NotificationRecord: ...
    def list_notifications(self, user_id: str) -> list[NotificationRecord]: ...
    def set_notification_read(self, user_id: str, notification_id: str, read: bool) -> NotificationRecord | None: ...
    def mark_all_notifications_read(self, user_id: str) -> int: ...

    def get_settings(self, user_id: str) -> SettingsState: ...
    def update_settings(self, user_id: str, patch: SettingsUpdateRequest) -> SettingsState: ...

    def add_activity(
        self,
        user_id: str,
        *,
        event: str,
        context: str,
        status: Literal["Completed", "Saved", "Verified", "Failed"],
    ) -> ActivityEventRecord: ...
    def list_activity(self, user_id: str) -> list[ActivityEventRecord]: ...

    def enqueue_object_deletion(self, storage_key: str, *, reason: str, last_error: str | None = None) -> str: ...
    def list_pending_object_deletions(self, *, limit: int = 25) -> list[dict[str, Any]]: ...
    def mark_object_deletion_resolved(self, deletion_id: str) -> None: ...
    def record_object_deletion_attempt(self, deletion_id: str, *, error: str) -> None: ...


def _default_settings(email: str = "researcher@radilens.local") -> SettingsState:
    return SettingsState(
        display_name="Research User",
        email=email,
        institution="Clinical Imaging Research Lab",
        research_role="Radiology AI Investigator",
        default_mode=AnalysisMode.COMPARATIVE,
        preferred_model=ModelId.DENSENET121,
        default_xai=XAITechnique.GRADCAM,
        notify_analysis_complete=True,
        notify_disagreement=True,
        notify_report_ready=True,
    )


class InMemoryStateStore:
    """Thread-safe owner-scoped in-memory repository for local dev and unit tests."""

    persistence_mode: Literal["in_memory_development_only", "postgresql"] = "in_memory_development_only"

    def __init__(self) -> None:
        self._lock = RLock()
        self._profiles: dict[str, dict[str, Any]] = {}
        self._reviewers: set[str] = set()
        self._uploads: dict[str, StoredUploadRecord] = {}
        self._jobs: dict[str, tuple[str, AnalysisJobResponse]] = {}
        self._artifacts: dict[tuple[str, str], dict[str, StoredArtifactRecord]] = {}
        self._patients: dict[tuple[str, str], _StoredPatient] = {}
        self._reports: dict[str, StoredReportRecord] = {}
        self._notifications: dict[str, list[NotificationRecord]] = {}
        self._activity: dict[str, list[ActivityEventRecord]] = {}
        self._settings: dict[str, SettingsState] = {}
        self._pending_deletions: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        return None

    def ensure_user_profile(self, *, user_id: str, email: str) -> None:
        with self._lock:
            if user_id not in self._profiles:
                now = datetime.now(timezone.utc).isoformat()
                self._profiles[user_id] = {
                    "user_id": user_id,
                    "email": email,
                    "display_name": "Research Operator" if user_id == "local-operator" else email.split("@")[0],
                    "institution": "",
                    "research_role": "",
                    "onboarded_at": now if user_id == "local-operator" else None,
                    "created_at": now,
                    "updated_at": now,
                }
            if user_id not in self._settings:
                self._settings[user_id] = _default_settings(email=email)

    def get_user_profile(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            prof = self._profiles.get(user_id)
            return dict(prof) if prof else None

    def complete_onboarding(
        self,
        user_id: str,
        *,
        display_name: str,
        institution: str,
        research_role: str,
    ) -> dict[str, Any]:
        with self._lock:
            prof = self._profiles.get(user_id)
            if prof is None:
                self.ensure_user_profile(user_id=user_id, email=f"{user_id}@users.radilens.local")
                prof = self._profiles[user_id]
            now = datetime.now(timezone.utc).isoformat()
            prof["display_name"] = display_name.strip()
            prof["institution"] = institution.strip()
            prof["research_role"] = research_role.strip()
            prof["onboarded_at"] = prof.get("onboarded_at") or now
            prof["updated_at"] = now
            cur_settings = self._settings.get(user_id) or _default_settings(email=prof["email"])
            self._settings[user_id] = cur_settings.model_copy(
                update={
                    "display_name": prof["display_name"],
                    "institution": prof["institution"] or cur_settings.institution,
                    "research_role": prof["research_role"] or cur_settings.research_role,
                }
            )
            return dict(prof)

    def is_authorized_reviewer(self, user_id: str) -> bool:
        with self._lock:
            return user_id in self._reviewers

    def grant_reviewer(self, user_id: str, *, granted_by: str, note: str | None = None) -> None:
        with self._lock:
            del granted_by, note
            self._reviewers.add(user_id)

    def _to_patient_record(self, raw: _StoredPatient) -> PatientRecord:
        linked_count = sum(
            1
            for owner_id, job in self._jobs.values()
            if owner_id == raw.user_id and job.patient_id == raw.patient_id
        )
        return PatientRecord(
            patient_id=raw.patient_id,
            full_name=raw.full_name,
            age_years=raw.age_years,
            gender=raw.gender,
            age_band=raw.age_band,
            sex=raw.sex,
            cohort=raw.cohort,
            notes=raw.notes,
            status=raw.status,
            created_at=raw.created_at,
            updated_at=raw.updated_at,
            analysis_count=linked_count,
        )

    def save_upload(self, user_id: str, record: StoredUploadRecord) -> None:
        with self._lock:
            record.user_id = user_id
            self._uploads[record.upload_id] = record

    def get_upload(self, user_id: str, upload_id: str) -> StoredUploadRecord | None:
        with self._lock:
            rec = self._uploads.get(upload_id)
            if rec is None or rec.user_id != user_id:
                return None
            return rec

    def list_uploads(self, user_id: str) -> list[StoredUploadRecord]:
        with self._lock:
            return [r for r in self._uploads.values() if r.user_id == user_id]

    def list_pending_uploads_for_review(self, *, limit: int = 50) -> list[StoredUploadRecord]:
        with self._lock:
            pending = [r for r in self._uploads.values() if r.review_status == "pending_review"]
            pending.sort(key=lambda r: r.created_at, reverse=True)
            return pending[:limit]

    def get_pending_upload_for_review(self, upload_id: str) -> StoredUploadRecord | None:
        with self._lock:
            rec = self._uploads.get(upload_id)
            if rec is None or rec.review_status != "pending_review":
                return None
            return rec

    def delete_upload(self, user_id: str, upload_id: str) -> StoredUploadRecord | None:
        with self._lock:
            rec = self._uploads.get(upload_id)
            if rec is None or rec.user_id != user_id:
                return None
            linked = sum(
                1 for owner_id, j in self._jobs.values() if owner_id == user_id and j.upload_id == upload_id
            )
            if linked > 0:
                raise UploadConflictError(
                    f"Cannot delete upload '{upload_id}' referenced by {linked} analysis job(s)."
                )
            return self._uploads.pop(upload_id)

    def get_storage_totals(self, user_id: str) -> tuple[int, int]:
        with self._lock:
            user_bytes = 0
            global_bytes = 0
            for u in self._uploads.values():
                global_bytes += u.size_bytes
                if u.user_id == user_id:
                    user_bytes += u.size_bytes
            for (owner_id, _aid), bucket in self._artifacts.items():
                for art in bucket.values():
                    global_bytes += art.size_bytes
                    if owner_id == user_id:
                        user_bytes += art.size_bytes
            for rep in self._reports.values():
                if rep.report.status == "ready":
                    global_bytes += rep.size_bytes
                    if rep.user_id == user_id:
                        user_bytes += rep.size_bytes
            return user_bytes, global_bytes

    def set_upload_review(
        self,
        upload_id: str,
        *,
        reviewer_user_id: str,
        decision: ReviewStatus,
        expected_sha256: str,
        note: str | None,
    ) -> StoredUploadRecord | None:
        with self._lock:
            rec = self._uploads.get(upload_id)
            if rec is None:
                return None
            if rec.sha256 != expected_sha256:
                raise ValueError("Uploaded image SHA-256 digest does not match expected_sha256.")
            rec.review_status = decision
            rec.reviewed_sha256 = expected_sha256
            rec.reviewer_note = note
            self.add_activity(
                rec.user_id,
                event=f"Upload review recorded ({decision} by {reviewer_user_id})",
                context=upload_id,
                status="Verified" if decision == "approved" else "Failed",
            )
            return rec

    def create_job(self, user_id: str, job: AnalysisJobResponse) -> None:
        with self._lock:
            self._jobs[job.analysis_id] = (user_id, job)

    def get_job(self, user_id: str, analysis_id: str) -> AnalysisJobResponse | None:
        with self._lock:
            entry = self._jobs.get(analysis_id)
            if entry is None or entry[0] != user_id:
                return None
            return entry[1]

    def list_jobs(self, user_id: str) -> list[AnalysisJobResponse]:
        with self._lock:
            owned = [job for owner_id, job in self._jobs.values() if owner_id == user_id]
            return sorted(owned, key=lambda j: j.submitted_at, reverse=True)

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
        with self._lock:
            entry = self._jobs.get(analysis_id)
            if entry is None or entry[0] != user_id:
                return None
            job = entry[1]
            if progress_pct is not None:
                job.progress_pct = progress_pct
            if progress_stage is not None:
                job.progress_stage = progress_stage
            if models_completed is not None:
                job.models_completed = models_completed
            if models_total is not None:
                job.models_total = models_total
            if explanations_completed is not None:
                job.explanations_completed = explanations_completed
            if explanations_total is not None:
                job.explanations_total = explanations_total
            if job_status is not None:
                job.job_status = job_status
            if started_at is not None:
                job.started_at = started_at
            if completed_at is not None:
                job.completed_at = completed_at
            if error is not None:
                job.error = error
            if result is not None:
                job.result = result
            return job

    def reconcile_interrupted_jobs(self) -> int:
        with self._lock:
            count = 0
            now = datetime.now(timezone.utc).isoformat()
            for _owner, job in self._jobs.values():
                if job.job_status in ("queued", "running"):
                    job.job_status = "failed"
                    job.completed_at = now
                    job.error = "Analysis interrupted by server restart before completion."
                    count += 1
            return count

    def save_artifacts(self, user_id: str, analysis_id: str, records: list[StoredArtifactRecord]) -> None:
        with self._lock:
            self._artifacts[(user_id, analysis_id)] = {r.item.artifact_id: r for r in records}

    def get_artifacts(self, user_id: str, analysis_id: str) -> list[StoredArtifactRecord]:
        with self._lock:
            return list(self._artifacts.get((user_id, analysis_id), {}).values())

    def list_artifacts_for_user(self, user_id: str) -> list[StoredArtifactRecord]:
        with self._lock:
            items: list[StoredArtifactRecord] = []
            for (owner_id, _anl_id), bucket in self._artifacts.items():
                if owner_id == user_id:
                    items.extend(bucket.values())
            return items

    def get_artifact(self, user_id: str, analysis_id: str, artifact_id: str) -> StoredArtifactRecord | None:
        with self._lock:
            return self._artifacts.get((user_id, analysis_id), {}).get(artifact_id)

    def create_patient(self, user_id: str, payload: PatientCreateRequest) -> PatientRecord:
        with self._lock:
            pid = (payload.patient_id or f"PT-{int(uuid.uuid4().int % 900000) + 100000}").upper()
            key = (user_id, pid)
            if key in self._patients:
                raise PatientConflictError(
                    f"Patient identifier '{pid}' already exists in your workspace."
                )
            now = datetime.now(timezone.utc).isoformat()
            raw = _StoredPatient(
                user_id=user_id,
                patient_id=pid,
                full_name=payload.full_name,
                age_years=payload.age_years,
                gender=payload.gender,
                age_band=payload.age_band,
                sex=payload.sex,
                cohort=payload.cohort,
                notes=payload.notes,
                status=payload.status,
                created_at=now,
                updated_at=now,
            )
            self._patients[key] = raw
            display_label = (payload.full_name or "").strip() or raw.patient_id
            self.add_activity(
                user_id,
                event="Created patient record",
                context=raw.patient_id,
                status="Saved",
            )
            self.add_notification(
                user_id,
                kind="patient",
                title=f"Patient Added — {display_label}",
                message=f"Patient record for {display_label} ({raw.patient_id}) registered.",
                related_id=raw.patient_id,
                link_to=f"/patients/{raw.patient_id}",
            )
            return self._to_patient_record(raw)

    def get_patient(self, user_id: str, patient_id: str) -> PatientRecord | None:
        with self._lock:
            raw = self._patients.get((user_id, patient_id.upper()))
            return self._to_patient_record(raw) if raw else None

    def list_patients(self, user_id: str) -> list[PatientRecord]:
        with self._lock:
            return [
                self._to_patient_record(raw)
                for (owner_id, _pid), raw in self._patients.items()
                if owner_id == user_id
            ]

    def update_patient(self, user_id: str, patient_id: str, patch: PatientUpdateRequest) -> PatientRecord | None:
        with self._lock:
            raw = self._patients.get((user_id, patient_id.upper()))
            if raw is None:
                return None
            if patch.full_name is not None:
                raw.full_name = patch.full_name
            if patch.age_years is not None:
                raw.age_years = patch.age_years
            if patch.gender is not None:
                raw.gender = patch.gender
            if patch.age_band is not None:
                raw.age_band = patch.age_band
            if patch.sex is not None:
                raw.sex = patch.sex
            if patch.cohort is not None:
                raw.cohort = patch.cohort
            if patch.notes is not None:
                raw.notes = patch.notes
            if patch.status is not None:
                raw.status = patch.status
            raw.updated_at = datetime.now(timezone.utc).isoformat()
            self.add_activity(
                user_id,
                event=f"Updated patient record ({raw.status})",
                context=raw.patient_id,
                status="Saved",
            )
            return self._to_patient_record(raw)

    def delete_patient(self, user_id: str, patient_id: str) -> bool:
        with self._lock:
            pid = patient_id.upper()
            key = (user_id, pid)
            if key not in self._patients:
                return False
            linked = sum(
                1
                for owner_id, job in self._jobs.values()
                if owner_id == user_id and job.patient_id == pid
            )
            if linked > 0:
                raise PatientConflictError(
                    f"Cannot delete patient '{pid}' with {linked} linked analysis record(s); archive the record instead."
                )
            del self._patients[key]
            self.add_activity(
                user_id,
                event="Deleted unlinked patient record",
                context=pid,
                status="Completed",
            )
            return True

    def save_report(self, user_id: str, record: StoredReportRecord) -> None:
        with self._lock:
            record.user_id = user_id
            self._reports[record.report.report_id] = record

    def get_report(self, user_id: str, report_id: str) -> StoredReportRecord | None:
        with self._lock:
            rec = self._reports.get(report_id)
            if rec is None or rec.user_id != user_id:
                return None
            return rec

    def find_ready_report_for_analysis(self, user_id: str, analysis_id: str) -> StoredReportRecord | None:
        with self._lock:
            for rec in self._reports.values():
                if (
                    rec.user_id == user_id
                    and rec.report.analysis_id == analysis_id
                    and rec.report.status == "ready"
                ):
                    return rec
            return None

    def list_reports(self, user_id: str) -> list[StoredReportRecord]:
        with self._lock:
            owned = [r for r in self._reports.values() if r.user_id == user_id]
            return sorted(owned, key=lambda r: r.report.updated_at, reverse=True)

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
        with self._lock:
            rec = self._reports.get(report_id)
            if rec is None or rec.user_id != user_id:
                return None
            if status is not None:
                rec.report.status = status
            rec.report.error = error
            if file_path is not None:
                rec.file_path = file_path
            if size_bytes is not None:
                rec.size_bytes = size_bytes
            elif file_path is not None:
                rec.size_bytes = file_path.stat().st_size if file_path.is_file() else 0
            rec.report.updated_at = datetime.now(timezone.utc).isoformat()
            return rec

    def delete_report(self, user_id: str, report_id: str) -> StoredReportRecord | None:
        with self._lock:
            rec = self._reports.get(report_id)
            if rec is None or rec.user_id != user_id:
                return None
            return self._reports.pop(report_id)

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
        with self._lock:
            item = NotificationRecord(
                notification_id=f"ntf_{uuid.uuid4().hex[:12]}",
                kind=kind,
                title=title,
                message=message,
                timestamp=datetime.now(timezone.utc).isoformat(),
                read=False,
                related_id=related_id,
                link_to=link_to,
            )
            self._notifications.setdefault(user_id, []).insert(0, item)
            return item

    def list_notifications(self, user_id: str) -> list[NotificationRecord]:
        with self._lock:
            return list(self._notifications.get(user_id, []))

    def set_notification_read(self, user_id: str, notification_id: str, read: bool) -> NotificationRecord | None:
        with self._lock:
            for item in self._notifications.get(user_id, []):
                if item.notification_id == notification_id:
                    item.read = read
                    return item
            return None

    def mark_all_notifications_read(self, user_id: str) -> int:
        with self._lock:
            changed = 0
            for item in self._notifications.get(user_id, []):
                if not item.read:
                    item.read = True
                    changed += 1
            return changed

    def get_settings(self, user_id: str) -> SettingsState:
        with self._lock:
            if user_id not in self._settings:
                self._settings[user_id] = _default_settings()
            return self._settings[user_id].model_copy(deep=True)

    def update_settings(self, user_id: str, patch: SettingsUpdateRequest) -> SettingsState:
        with self._lock:
            cur = self._settings.get(user_id) or _default_settings()
            merged = cur.model_dump()
            merged.update(patch.model_dump(exclude_none=True))
            validated = SettingsState.model_validate(merged)
            self._settings[user_id] = validated
            self.add_activity(
                user_id,
                event="Updated workspace settings and defaults",
                context=f"mode={validated.default_mode.value}, model={validated.preferred_model.value}, xai={validated.default_xai.value}",
                status="Saved",
            )
            return validated.model_copy(deep=True)

    def add_activity(
        self,
        user_id: str,
        *,
        event: str,
        context: str,
        status: Literal["Completed", "Saved", "Verified", "Failed"],
    ) -> ActivityEventRecord:
        with self._lock:
            entry = ActivityEventRecord(
                event_id=f"act_{uuid.uuid4().hex[:10]}",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                event=event,
                context=context,
                status=status,
            )
            self._activity.setdefault(user_id, []).insert(0, entry)
            return entry

    def list_activity(self, user_id: str) -> list[ActivityEventRecord]:
        with self._lock:
            return list(self._activity.get(user_id, []))

    def enqueue_object_deletion(self, storage_key: str, *, reason: str, last_error: str | None = None) -> str:
        with self._lock:
            deletion_id = f"del_{uuid.uuid4().hex[:12]}"
            self._pending_deletions[deletion_id] = {
                "deletion_id": deletion_id,
                "storage_key": storage_key,
                "reason": reason,
                "attempts": 0,
                "last_error": last_error,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            return deletion_id

    def list_pending_object_deletions(self, *, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in list(self._pending_deletions.values())[:limit]]

    def mark_object_deletion_resolved(self, deletion_id: str) -> None:
        with self._lock:
            self._pending_deletions.pop(deletion_id, None)

    def record_object_deletion_attempt(self, deletion_id: str, *, error: str) -> None:
        with self._lock:
            rec = self._pending_deletions.get(deletion_id)
            if rec is not None:
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                rec["last_error"] = error
                rec["last_attempt_at"] = datetime.now(timezone.utc).isoformat()
