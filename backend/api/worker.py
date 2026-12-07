"""Bounded single-worker local inference executor running outside the FastAPI event loop."""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.api.config import ApiSettings
from backend.api.schemas import AnalysisJobResponse, ArtifactItem, JobStatus
from backend.api.security import is_path_within
from backend.api.storage import StateRepository, StoredArtifactRecord
from backend.ml.security import sanitize_error_message
from backend.ml.validation import validate_and_load_image
from backend.schemas import AnalysisRequest, AnalysisResponse

logger = logging.getLogger("radilens.api.worker")


class QueueFullError(RuntimeError):
    """Raised when the bounded local inference queue is full."""


@dataclass(frozen=True)
class QueuedInferenceTask:
    analysis_id: str
    upload_id: str
    request: AnalysisRequest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _map_response_status(status: str) -> JobStatus:
    if status == "success":
        return "completed"
    if status == "partial_success":
        return "partial_success"
    return "failed"


class InferenceWorker:
    """Single bounded background worker thread for CPU-first PyTorch execution."""

    def __init__(
        self,
        *,
        pipeline: Any,
        store: StateRepository,
        settings: ApiSettings,
    ) -> None:
        self._pipeline = pipeline
        self._store = store
        self._settings = settings
        self._queue: queue.Queue[QueuedInferenceTask | None] = queue.Queue(
            maxsize=max(1, settings.max_queued_jobs)
        )
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="radilens-inference-worker",
            daemon=False,
        )
        self._thread.start()

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    def submit(self, task: QueuedInferenceTask) -> None:
        if self._stop_event.is_set():
            raise RuntimeError("Inference worker is shutting down.")
        try:
            self._queue.put_nowait(task)
        except queue.Full as exc:
            raise QueueFullError(
                f"Inference queue capacity ({self._settings.max_queued_jobs}) is exhausted."
            ) from exc

    def shutdown(self, wait: bool = True) -> None:
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if wait and self._thread.is_alive():
            self._thread.join()

    def _run_loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                break
            try:
                self._execute_task(task)
            finally:
                self._queue.task_done()

    def _execute_task(self, task: QueuedInferenceTask) -> None:
        started_at = datetime.now(timezone.utc).isoformat()
        self._store.update_job(
            task.analysis_id,
            job_status="running",
            started_at=started_at,
        )

        upload = self._store.get_upload(task.upload_id)
        if upload is None or not upload.stored_path.is_file():
            self._store.update_job(
                task.analysis_id,
                job_status="failed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error="Uploaded image record is missing on server.",
            )
            return

        if upload.review_status != "approved" or upload.reviewed_sha256 != upload.sha256:
            self._store.update_job(
                task.analysis_id,
                job_status="failed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error="Upload has not passed trusted operator review for its exact SHA-256 digest.",
            )
            return

        actual_digest = _sha256_file(upload.stored_path)
        if actual_digest != upload.sha256:
            self._store.update_job(
                task.analysis_id,
                job_status="failed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error="Stored upload failed integrity verification prior to inference.",
            )
            return

        try:
            # Trusted server-side orchestration is the sole caller permitted to pass trusted_reviewed_input=True.
            result: AnalysisResponse = self._pipeline.analyze(
                upload.stored_path,
                request=task.request,
                trusted_reviewed_input=True,
            )
            if task.request.save_artifacts:
                artifacts = self._collect_artifacts(
                    analysis_id=task.analysis_id,
                    upload_path=upload.stored_path,
                    result=result,
                )
                self._store.save_artifacts(task.analysis_id, artifacts)

            self._store.update_job(
                task.analysis_id,
                job_status=_map_response_status(result.status),
                completed_at=datetime.now(timezone.utc).isoformat(),
                result=result,
                error=result.errors[0] if result.status == "failed" and result.errors else None,
            )
        except Exception as exc:
            logger.exception("Unhandled worker error for %s", task.analysis_id)
            self._store.update_job(
                task.analysis_id,
                job_status="failed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error=sanitize_error_message(exc, "inference_worker"),
            )

    def _collect_artifacts(
        self,
        *,
        analysis_id: str,
        upload_path: Path,
        result: AnalysisResponse,
    ) -> list[StoredArtifactRecord]:
        outputs_root = Path(self._pipeline.config.outputs_dir)
        prefix = result.request_id
        records: list[StoredArtifactRecord] = []

        def _register(
            path: Path,
            kind: Any,
            label: str,
            model_id: str | None = None,
            technique: str | None = None,
            target_class: str | None = None,
        ) -> None:
            if not path.is_file() or not is_path_within(path, outputs_root):
                return
            art_id = f"art_{uuid.uuid4().hex[:10]}"
            item = ArtifactItem(
                artifact_id=art_id,
                analysis_id=analysis_id,
                kind=kind,
                label=label,
                model_id=model_id,
                technique=technique,
                target_class=target_class,
                media_type="image/png",
                url=f"{self._settings.api_prefix}/analyses/{analysis_id}/artifacts/{art_id}",
            )
            records.append(StoredArtifactRecord(item=item, file_path=path))

        # 1. Normalized original image (saved only when validation succeeded)
        if result.validation.valid:
            _, norm_img = validate_and_load_image(upload_path, config=self._pipeline.config)
            if norm_img is not None:
                norm_dir = outputs_root / "normalized"
                norm_dir.mkdir(parents=True, exist_ok=True)
                norm_path = norm_dir / f"{prefix}_normalized.png"
                norm_img.save(norm_path, format="PNG")
                _register(norm_path, "normalized_image", "Normalized Input Radiograph")

        # 2. Segmentation artifacts
        seg_dir = outputs_root / "segmentation"
        seg_specs: list[tuple[str, str, str]] = [
            (f"{prefix}_combined_mask.png", "segmentation_combined_mask", "Combined Lung Mask"),
            (f"{prefix}_left_mask.png", "segmentation_left_mask", "Left Lung Mask"),
            (f"{prefix}_right_mask.png", "segmentation_right_mask", "Right Lung Mask"),
            (f"{prefix}_lung_focused.png", "segmentation_lung_focused", "Lung-Focused Input"),
            (f"{prefix}_overlay.png", "segmentation_overlay", "Lung Segmentation Overlay"),
        ]
        for filename, kind, label in seg_specs:
            _register(seg_dir / filename, kind, label)

        # 3. XAI artifacts associated with model, technique, and explained target class
        xai_dir = outputs_root / "xai"
        for exp in result.explanations:
            if exp.status != "success":
                continue
            mid = exp.model_id.value if hasattr(exp.model_id, "value") else str(exp.model_id)
            tech = exp.technique.value if hasattr(exp.technique, "value") else str(exp.technique)
            base = f"{prefix}_{mid}_{tech}"
            _register(
                xai_dir / f"{base}_heatmap.png",
                "xai_heatmap",
                f"{mid} · {tech} Heatmap",
                model_id=mid,
                technique=tech,
                target_class=exp.explained_target_class,
            )
            _register(
                xai_dir / f"{base}_overlay.png",
                "xai_overlay",
                f"{mid} · {tech} Overlay",
                model_id=mid,
                technique=tech,
                target_class=exp.explained_target_class,
            )
            if exp.attribution_type == "signed_contribution":
                _register(
                    xai_dir / f"{base}_positive_overlay.png",
                    "xai_positive_overlay",
                    f"{mid} · {tech} Positive Attribution",
                    model_id=mid,
                    technique=tech,
                    target_class=exp.explained_target_class,
                )
                _register(
                    xai_dir / f"{base}_negative_overlay.png",
                    "xai_negative_overlay",
                    f"{mid} · {tech} Negative Attribution",
                    model_id=mid,
                    technique=tech,
                    target_class=exp.explained_target_class,
                )

        return records
