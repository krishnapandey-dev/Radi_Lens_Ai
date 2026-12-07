"""Bounded single-worker local inference executor running outside the FastAPI event loop."""

from __future__ import annotations

from collections import deque
import hashlib
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.api.config import ApiSettings
from backend.api.schemas import ArtifactItem, JobStatus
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
    user_id: str
    upload_id: str
    request: AnalysisRequest


def _map_response_status(status: str) -> JobStatus:
    if status == "success":
        return "completed"
    if status == "partial_success":
        return "partial_success"
    return "failed"


def sanitize_public_analysis_response(response: AnalysisResponse) -> AnalysisResponse:
    """Strip internal filesystem paths and internal URIs while preserving scientific metadata."""
    clean = response.model_copy(deep=True)
    if clean.segmentation is not None:
        clean.segmentation.combined_mask_path = None
        clean.segmentation.left_mask_path = None
        clean.segmentation.right_mask_path = None
        clean.segmentation.lung_focused_image_path = None
        clean.segmentation.overlay_path = None

    for exp in clean.explanations:
        exp.heatmap_path = None
        exp.overlay_path = None
        exp.positive_map_path = None
        exp.negative_map_path = None
        exp.raw_artifact_path = None
        exp.artifact_uri = None

    return clean


class InferenceWorker:
    """Single bounded background worker thread carrying explicit owner identity per task."""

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
        self._max_queue = max(1, settings.max_queued_jobs)
        self._queue: deque[QueuedInferenceTask] = deque()
        self._cond = threading.Condition()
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
        with self._cond:
            return len(self._queue)

    def submit(
        self,
        task: QueuedInferenceTask,
        *,
        on_accept: Callable[[], None] | None = None,
    ) -> None:
        """Atomically enqueue a job only if queue capacity permits; never creates orphaned failed jobs."""
        with self._cond:
            if self._stop_event.is_set():
                raise RuntimeError("Inference worker is shutting down.")
            if len(self._queue) >= self._max_queue:
                raise QueueFullError(
                    f"Inference queue capacity ({self._max_queue}) is exhausted."
                )
            if on_accept is not None:
                on_accept()
            self._queue.append(task)
            self._cond.notify_all()

    def shutdown(self, wait: bool = True) -> None:
        """Stop worker cleanly even when the queue is full (prevents indefinite waiting)."""
        unstarted: list[QueuedInferenceTask] = []
        with self._cond:
            self._stop_event.set()
            while self._queue:
                unstarted.append(self._queue.popleft())
            self._cond.notify_all()

        now = datetime.now(timezone.utc).isoformat()
        for task in unstarted:
            try:
                self._store.update_job(
                    task.user_id,
                    task.analysis_id,
                    job_status="failed",
                    completed_at=now,
                    error="Inference worker shut down before queued execution started.",
                )
            except Exception:
                logger.exception("Failed to reconcile unstarted task %s during shutdown", task.analysis_id)

        if wait and self._thread.is_alive():
            self._thread.join()

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop_event.is_set():
                    self._cond.wait()
                if self._stop_event.is_set():
                    return
                task = self._queue.popleft()
            try:
                self._execute_task(task)
            except Exception:
                # Outer guard ensures a storage/unexpected error can never terminate the worker thread.
                logger.exception("Unhandled error inside worker loop for task %s", task.analysis_id)

    def _execute_task(self, task: QueuedInferenceTask) -> None:
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            self._store.update_job(
                task.user_id,
                task.analysis_id,
                job_status="running",
                started_at=started_at,
            )

            upload = self._store.get_upload(task.user_id, task.upload_id)
            if upload is None:
                self._record_failure(task, "Uploaded image record is missing for caller.")
                return

            if upload.review_status != "approved" or upload.reviewed_sha256 != upload.sha256:
                self._record_failure(
                    task,
                    "Upload has not passed trusted reviewer approval for its exact SHA-256 digest.",
                )
                return

            try:
                if not upload.stored_path.is_file():
                    self._record_failure(task, "Uploaded image binary is missing on server.")
                    return
                verified_bytes = upload.stored_path.read_bytes()
            except OSError as exc:
                self._record_failure(
                    task,
                    f"Failed to read uploaded image: {sanitize_error_message(exc, 'upload_read')}",
                )
                return

            actual_digest = hashlib.sha256(verified_bytes).hexdigest()
            if actual_digest != upload.sha256 or actual_digest != upload.reviewed_sha256:
                self._record_failure(
                    task,
                    "Stored upload failed integrity verification prior to inference.",
                )
                return

            # Trusted server-side orchestration is the sole caller permitted to pass trusted_reviewed_input=True.
            raw_result: AnalysisResponse = self._pipeline.analyze(
                verified_bytes,
                request=task.request,
                trusted_reviewed_input=True,
            )
            if task.request.save_artifacts:
                artifacts = self._collect_artifacts(
                    analysis_id=task.analysis_id,
                    verified_bytes=verified_bytes,
                    result=raw_result,
                )
                self._store.save_artifacts(task.user_id, task.analysis_id, artifacts)

            public_result = sanitize_public_analysis_response(raw_result)
            job_status = _map_response_status(public_result.status)
            err_msg = (
                public_result.errors[0]
                if public_result.status == "failed" and public_result.errors
                else None
            )
            self._store.update_job(
                task.user_id,
                task.analysis_id,
                job_status=job_status,
                completed_at=datetime.now(timezone.utc).isoformat(),
                result=public_result,
                error=err_msg,
            )
            self._emit_job_events(task.user_id, task.analysis_id, job_status, public_result)
        except Exception as exc:
            logger.exception("Unhandled worker error for %s", task.analysis_id)
            self._record_failure(task, sanitize_error_message(exc, "inference_worker"))

    def _record_failure(self, task: QueuedInferenceTask, error_message: str) -> None:
        try:
            self._store.update_job(
                task.user_id,
                task.analysis_id,
                job_status="failed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error=error_message,
            )
            self._store.add_notification(
                task.user_id,
                kind="failed",
                title=f"Analysis Failed — {task.analysis_id}",
                message=error_message,
                related_id=task.analysis_id,
                link_to=f"/results/{task.analysis_id}",
            )
            self._store.add_activity(
                task.user_id,
                event="Analysis failed",
                context=task.analysis_id,
                status="Failed",
            )
        except Exception:
            logger.exception("Failed to record failure state for %s", task.analysis_id)

    def _emit_job_events(
        self,
        user_id: str,
        analysis_id: str,
        job_status: JobStatus,
        result: AnalysisResponse,
    ) -> None:
        settings = self._store.get_settings(user_id)
        if job_status == "failed":
            kind = "failed"
            title = f"Analysis Failed — {analysis_id}"
            msg = result.errors[0] if result.errors else "Inference did not complete."
            act_status = "Failed"
        elif job_status == "partial_success":
            kind = "partial"
            title = f"Analysis Partial Success — {analysis_id}"
            msg = result.warnings[0] if result.warnings else "Completed with degraded optional stage."
            act_status = "Completed"
        else:
            kind = "completed"
            title = f"Analysis Completed — {analysis_id}"
            msg = f"{result.mode.value} inference finished across {len(result.predictions)} model(s)."
            act_status = "Completed"

        if settings.notify_analysis_complete or job_status != "completed":
            self._store.add_notification(
                user_id,
                kind=kind,  # type: ignore[arg-type]
                title=title,
                message=msg,
                related_id=analysis_id,
                link_to=f"/results/{analysis_id}",
            )
        if (
            settings.notify_disagreement
            and result.comparison is not None
            and result.comparison.unanimous_agreement is False
        ):
            self._store.add_notification(
                user_id,
                kind="partial",
                title=f"Model Disagreement Observed — {analysis_id}",
                message=result.comparison.disagreement_summary or "Models produced mixed class votes.",
                related_id=analysis_id,
                link_to=f"/results/{analysis_id}/comparison",
            )
        self._store.add_activity(
            user_id,
            event=f"Executed {result.mode.value} analysis ({job_status})",
            context=analysis_id,
            status=act_status,  # type: ignore[arg-type]
        )

    def _collect_artifacts(
        self,
        *,
        analysis_id: str,
        verified_bytes: bytes,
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
            records.append(
                StoredArtifactRecord(
                    item=item,
                    file_path=path,
                    size_bytes=path.stat().st_size,
                )
            )

        if result.validation.valid:
            _, norm_img = validate_and_load_image(verified_bytes, config=self._pipeline.config)
            if norm_img is not None:
                try:
                    norm_dir = outputs_root / "normalized"
                    norm_dir.mkdir(parents=True, exist_ok=True)
                    norm_path = norm_dir / f"{prefix}_normalized.png"
                    norm_img.save(norm_path, format="PNG")
                    _register(norm_path, "normalized_image", "Normalized Input Radiograph")
                finally:
                    norm_img.close()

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
