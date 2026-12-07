"""Replaceable development-only in-memory storage interface for all SaaS and AI records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
import uuid
from typing import Literal, Protocol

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


@dataclass
class StoredUploadRecord:
    upload_id: str
    original_filename: str
    stored_path: Path
    detected_format: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    review_status: ReviewStatus = "pending_review"
    reviewed_sha256: str | None = None
    reviewer_note: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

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
            created_at=self.created_at,
            image_url=f"{api_prefix}/uploads/{self.upload_id}/image",
        )


@dataclass
class StoredArtifactRecord:
    item: ArtifactItem
    file_path: Path


@dataclass
class _StoredPatient:
    patient_id: str
    age_band: str
    sex: Literal["F", "M", "Unspecified"]
    cohort: str | None
    notes: str
    status: Literal["Active", "Archived"]
    created_at: str
    updated_at: str


@dataclass
class StoredReportRecord:
    report: ReportRecord
    file_path: Path


class StateRepository(Protocol):
    """Small replaceable storage interface (in-memory for Phase 3; DB in Phase 4)."""

    def save_upload(self, record: StoredUploadRecord) -> None: ...
    def get_upload(self, upload_id: str) -> StoredUploadRecord | None: ...
    def set_upload_review(
        self,
        upload_id: str,
        decision: ReviewStatus,
        expected_sha256: str,
        note: str | None,
    ) -> StoredUploadRecord | None: ...
    def create_job(self, job: AnalysisJobResponse) -> None: ...
    def get_job(self, analysis_id: str) -> AnalysisJobResponse | None: ...
    def list_jobs(self) -> list[AnalysisJobResponse]: ...
    def update_job(
        self,
        analysis_id: str,
        *,
        job_status: JobStatus | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        error: str | None = None,
        result: AnalysisResponse | None = None,
    ) -> AnalysisJobResponse | None: ...
    def save_artifacts(self, analysis_id: str, records: list[StoredArtifactRecord]) -> None: ...
    def get_artifacts(self, analysis_id: str) -> list[StoredArtifactRecord]: ...
    def get_artifact(self, analysis_id: str, artifact_id: str) -> StoredArtifactRecord | None: ...

    # Patient management
    def create_patient(self, payload: PatientCreateRequest) -> PatientRecord: ...
    def get_patient(self, patient_id: str) -> PatientRecord | None: ...
    def list_patients(self) -> list[PatientRecord]: ...
    def update_patient(self, patient_id: str, patch: PatientUpdateRequest) -> PatientRecord | None: ...
    def delete_patient(self, patient_id: str) -> bool: ...

    # Reports
    def save_report(self, record: StoredReportRecord) -> None: ...
    def get_report(self, report_id: str) -> StoredReportRecord | None: ...
    def find_ready_report_for_analysis(self, analysis_id: str) -> StoredReportRecord | None: ...
    def list_reports(self) -> list[StoredReportRecord]: ...
    def update_report(
        self,
        report_id: str,
        *,
        status: ReportStatus | None = None,
        error: str | None = None,
        file_path: Path | None = None,
    ) -> StoredReportRecord | None: ...
    def delete_report(self, report_id: str) -> StoredReportRecord | None: ...

    # Notifications, Settings & Activity
    def add_notification(
        self,
        *,
        kind: Literal["completed", "partial", "failed", "report", "patient"],
        title: str,
        message: str,
        related_id: str | None = None,
        link_to: str | None = None,
    ) -> NotificationRecord: ...
    def list_notifications(self) -> list[NotificationRecord]: ...
    def set_notification_read(self, notification_id: str, read: bool) -> NotificationRecord | None: ...
    def mark_all_notifications_read(self) -> int: ...
    def get_settings(self) -> SettingsState: ...
    def update_settings(self, patch: SettingsUpdateRequest) -> SettingsState: ...
    def add_activity(
        self,
        *,
        event: str,
        context: str,
        status: Literal["Completed", "Saved", "Verified", "Failed"],
    ) -> ActivityEventRecord: ...
    def list_activity(self) -> list[ActivityEventRecord]: ...


class InMemoryStateStore:
    """Thread-safe in-memory repository shared across all Phase 3.2 endpoints."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._uploads: dict[str, StoredUploadRecord] = {}
        self._jobs: dict[str, AnalysisJobResponse] = {}
        self._artifacts: dict[str, dict[str, StoredArtifactRecord]] = {}
        self._patients: dict[str, _StoredPatient] = {}
        self._reports: dict[str, StoredReportRecord] = {}
        self._notifications: list[NotificationRecord] = []
        self._activity: list[ActivityEventRecord] = []
        self._settings = SettingsState(
            display_name="Research Operator",
            email="operator@radilens.local",
            institution="Clinical Imaging Research Lab",
            research_role="Radiology AI Investigator",
            default_mode=AnalysisMode.COMPARATIVE,
            preferred_model=ModelId.DENSENET121,
            default_xai=XAITechnique.GRADCAM,
            notify_analysis_complete=True,
            notify_disagreement=True,
            notify_report_ready=True,
        )

    def _to_patient_record(self, raw: _StoredPatient) -> PatientRecord:
        linked_count = sum(1 for j in self._jobs.values() if j.patient_id == raw.patient_id)
        return PatientRecord(
            patient_id=raw.patient_id,
            age_band=raw.age_band,
            sex=raw.sex,
            cohort=raw.cohort,
            notes=raw.notes,
            status=raw.status,
            created_at=raw.created_at,
            updated_at=raw.updated_at,
            analysis_count=linked_count,
        )

    def save_upload(self, record: StoredUploadRecord) -> None:
        with self._lock:
            self._uploads[record.upload_id] = record

    def get_upload(self, upload_id: str) -> StoredUploadRecord | None:
        with self._lock:
            return self._uploads.get(upload_id)

    def set_upload_review(
        self,
        upload_id: str,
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
                event=f"Upload review recorded ({decision})",
                context=upload_id,
                status="Verified" if decision == "approved" else "Failed",
            )
            return rec

    def create_job(self, job: AnalysisJobResponse) -> None:
        with self._lock:
            self._jobs[job.analysis_id] = job

    def get_job(self, analysis_id: str) -> AnalysisJobResponse | None:
        with self._lock:
            return self._jobs.get(analysis_id)

    def list_jobs(self) -> list[AnalysisJobResponse]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.submitted_at, reverse=True)

    def update_job(
        self,
        analysis_id: str,
        *,
        job_status: JobStatus | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        error: str | None = None,
        result: AnalysisResponse | None = None,
    ) -> AnalysisJobResponse | None:
        with self._lock:
            job = self._jobs.get(analysis_id)
            if job is None:
                return None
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

    def save_artifacts(self, analysis_id: str, records: list[StoredArtifactRecord]) -> None:
        with self._lock:
            self._artifacts[analysis_id] = {r.item.artifact_id: r for r in records}

    def get_artifacts(self, analysis_id: str) -> list[StoredArtifactRecord]:
        with self._lock:
            return list(self._artifacts.get(analysis_id, {}).values())

    def get_artifact(self, analysis_id: str, artifact_id: str) -> StoredArtifactRecord | None:
        with self._lock:
            return self._artifacts.get(analysis_id, {}).get(artifact_id)

    def create_patient(self, payload: PatientCreateRequest) -> PatientRecord:
        with self._lock:
            if payload.patient_id in self._patients:
                raise PatientConflictError(
                    f"Patient identifier '{payload.patient_id}' already exists."
                )
            now = datetime.now(timezone.utc).isoformat()
            raw = _StoredPatient(
                patient_id=payload.patient_id,
                age_band=payload.age_band,
                sex=payload.sex,
                cohort=payload.cohort,
                notes=payload.notes,
                status=payload.status,
                created_at=now,
                updated_at=now,
            )
            self._patients[raw.patient_id] = raw
            self.add_activity(
                event="Created pseudonymous patient record",
                context=raw.patient_id,
                status="Saved",
            )
            self.add_notification(
                kind="patient",
                title=f"Patient Created — {raw.patient_id}",
                message=f"Pseudonymous cohort record {raw.patient_id} ({raw.status}) registered.",
                related_id=raw.patient_id,
                link_to=f"/patients/{raw.patient_id}",
            )
            return self._to_patient_record(raw)

    def get_patient(self, patient_id: str) -> PatientRecord | None:
        with self._lock:
            raw = self._patients.get(patient_id.upper())
            return self._to_patient_record(raw) if raw else None

    def list_patients(self) -> list[PatientRecord]:
        with self._lock:
            return [self._to_patient_record(raw) for raw in self._patients.values()]

    def update_patient(self, patient_id: str, patch: PatientUpdateRequest) -> PatientRecord | None:
        with self._lock:
            raw = self._patients.get(patient_id.upper())
            if raw is None:
                return None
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
                event=f"Updated patient record ({raw.status})",
                context=raw.patient_id,
                status="Saved",
            )
            return self._to_patient_record(raw)

    def delete_patient(self, patient_id: str) -> bool:
        with self._lock:
            key = patient_id.upper()
            if key not in self._patients:
                return False
            linked = sum(1 for j in self._jobs.values() if j.patient_id == key)
            if linked > 0:
                raise PatientConflictError(
                    f"Cannot delete patient '{key}' with {linked} linked analysis record(s); archive the record instead."
                )
            del self._patients[key]
            self.add_activity(
                event="Deleted unlinked patient record",
                context=key,
                status="Completed",
            )
            return True

    def save_report(self, record: StoredReportRecord) -> None:
        with self._lock:
            self._reports[record.report.report_id] = record

    def get_report(self, report_id: str) -> StoredReportRecord | None:
        with self._lock:
            return self._reports.get(report_id)

    def find_ready_report_for_analysis(self, analysis_id: str) -> StoredReportRecord | None:
        with self._lock:
            for rec in self._reports.values():
                if (
                    rec.report.analysis_id == analysis_id
                    and rec.report.status == "ready"
                    and rec.file_path.is_file()
                ):
                    return rec
            return None

    def list_reports(self) -> list[StoredReportRecord]:
        with self._lock:
            return sorted(
                self._reports.values(),
                key=lambda r: r.report.updated_at,
                reverse=True,
            )

    def update_report(
        self,
        report_id: str,
        *,
        status: ReportStatus | None = None,
        error: str | None = None,
        file_path: Path | None = None,
    ) -> StoredReportRecord | None:
        with self._lock:
            rec = self._reports.get(report_id)
            if rec is None:
                return None
            if status is not None:
                rec.report.status = status
            rec.report.error = error
            if file_path is not None:
                rec.file_path = file_path
            rec.report.updated_at = datetime.now(timezone.utc).isoformat()
            return rec

    def delete_report(self, report_id: str) -> StoredReportRecord | None:
        with self._lock:
            return self._reports.pop(report_id, None)

    def add_notification(
        self,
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
            self._notifications.insert(0, item)
            return item

    def list_notifications(self) -> list[NotificationRecord]:
        with self._lock:
            return list(self._notifications)

    def set_notification_read(self, notification_id: str, read: bool) -> NotificationRecord | None:
        with self._lock:
            for item in self._notifications:
                if item.notification_id == notification_id:
                    item.read = read
                    return item
            return None

    def mark_all_notifications_read(self) -> int:
        with self._lock:
            changed = 0
            for item in self._notifications:
                if not item.read:
                    item.read = True
                    changed += 1
            return changed

    def get_settings(self) -> SettingsState:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def update_settings(self, patch: SettingsUpdateRequest) -> SettingsState:
        with self._lock:
            merged = self._settings.model_dump()
            updates = patch.model_dump(exclude_none=True)
            merged.update(updates)
            validated = SettingsState.model_validate(merged)
            self._settings = validated
            self.add_activity(
                event="Updated workspace settings and defaults",
                context=f"mode={validated.default_mode.value}, model={validated.preferred_model.value}, xai={validated.default_xai.value}",
                status="Saved",
            )
            return validated.model_copy(deep=True)

    def add_activity(
        self,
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
            self._activity.insert(0, entry)
            return entry

    def list_activity(self) -> list[ActivityEventRecord]:
        with self._lock:
            return list(self._activity)
