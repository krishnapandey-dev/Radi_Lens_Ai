"""Replaceable development-only in-memory storage interface for uploads, jobs, and artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Protocol

from backend.api.schemas import (
    AnalysisJobResponse,
    ArtifactItem,
    JobStatus,
    PublicUploadResponse,
    ReviewStatus,
)
from backend.schemas import AnalysisResponse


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


class StateRepository(Protocol):
    """Small replaceable storage interface (in-memory for Phase 3.1; DB in Phase 4)."""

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


class InMemoryStateStore:
    """Thread-safe in-memory repository for local development and testing."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._uploads: dict[str, StoredUploadRecord] = {}
        self._jobs: dict[str, AnalysisJobResponse] = {}
        self._artifacts: dict[str, dict[str, StoredArtifactRecord]] = {}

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
            return rec

    def create_job(self, job: AnalysisJobResponse) -> None:
        with self._lock:
            self._jobs[job.analysis_id] = job

    def get_job(self, analysis_id: str) -> AnalysisJobResponse | None:
        with self._lock:
            return self._jobs.get(analysis_id)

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
