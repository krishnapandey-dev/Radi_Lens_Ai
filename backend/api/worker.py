"""Bounded single-worker local inference executor integrated with private ObjectStorage."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
import logging
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

from backend.api.config import ApiSettings
from backend.api.object_storage import (
    ObjectNotFoundError,
    ObjectStorage,
    ObjectStorageError,
    StorageQuotaExceededError,
    StorageQuotaManager,
    build_artifact_key,
    drain_pending_object_deletions,
    safe_delete_object_or_enqueue,
)
from backend.api.schemas import ArtifactItem, JobStatus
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
    enqueued_at: float = field(default_factory=time.monotonic)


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
        storage: ObjectStorage,
        quota: StorageQuotaManager,
        settings: ApiSettings,
    ) -> None:
        self._pipeline = pipeline
        self._store = store
        self._storage = storage
        self._quota = quota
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
                logger.exception("Unhandled error inside worker loop for task %s", task.analysis_id)
            try:
                drain_pending_object_deletions(self._store, self._storage, limit=10)
            except Exception:
                logger.debug("Deferred deletion drain skipped", exc_info=True)

    def _execute_task(self, task: QueuedInferenceTask) -> None:
        exec_start = time.monotonic()
        queue_wait_ms = max(0, int((exec_start - task.enqueued_at) * 1000))
        started_at = datetime.now(timezone.utc).isoformat()
        logger.info("job_id=%s stage=start queue_wait_ms=%d", task.analysis_id, queue_wait_ms)
        if queue_wait_ms > 600_000:
            self._record_failure(task, "Queued analysis expired before execution.")
            return
        try:
            self._store.update_job(
                task.user_id,
                task.analysis_id,
                job_status="running",
                started_at=started_at,
                progress_pct=10,
                progress_stage="Preparing your X-ray",
            )

            upload = self._store.get_upload(task.user_id, task.upload_id)
            if upload is None:
                self._record_failure(task, "Uploaded image record is missing for caller.")
                return

            if upload.review_status not in ("auto_accepted", "approved") or upload.reviewed_sha256 != upload.sha256:
                self._record_failure(
                    task,
                    "This image has not passed chest X-ray validation for its exact file digest.",
                )
                return

            is_human_approved = upload.review_status == "approved"
            is_auto_accepted = False
            if upload.review_status == "auto_accepted":
                expected_method = getattr(self._pipeline, "AUTO_VALIDATION_METHOD", "cxr_auto_validation_v1")
                expected_policy = getattr(self._pipeline, "AUTO_VALIDATION_POLICY_VERSION", "2026-12-08.v1")
                if (
                    upload.validation_source != "auto_policy"
                    or upload.validation_method != expected_method
                    or upload.validation_policy_version != expected_policy
                ):
                    self._record_failure(
                        task,
                        "This image's automatic validation record is incomplete or outdated. Please re-upload the image.",
                    )
                    return
                is_auto_accepted = True

            try:
                verified_bytes = self._storage.get_bytes(str(upload.stored_path))
            except ObjectNotFoundError:
                self._record_failure(task, "Uploaded image object is missing in private storage.")
                return
            except ObjectStorageError as exc:
                self._record_failure(
                    task,
                    f"Failed to retrieve uploaded image from object storage: {sanitize_error_message(exc, 'storage_read')}",
                )
                return

            actual_digest = hashlib.sha256(verified_bytes).hexdigest()
            if actual_digest != upload.sha256 or actual_digest != upload.reviewed_sha256:
                self._record_failure(
                    task,
                    "Stored upload failed SHA-256 integrity verification prior to inference.",
                )
                return

            def _on_progress(stage: str, pct: int, m_done: int, x_done: int) -> None:
                self._store.update_job(
                    task.user_id,
                    task.analysis_id,
                    progress_pct=pct,
                    progress_stage=stage,
                    models_completed=m_done,
                    explanations_completed=x_done,
                )

            sig_params = inspect.signature(self._pipeline.analyze).parameters
            analyze_kwargs: dict[str, Any] = {
                "request": task.request,
                "trusted_reviewed_input": is_human_approved,
            }
            if "auto_validated_input" in sig_params:
                analyze_kwargs["auto_validated_input"] = is_auto_accepted
            if "progress_callback" in sig_params:
                analyze_kwargs["progress_callback"] = _on_progress

            # Trusted server-side orchestration passes distinct flags for human-reviewed vs auto-validated inputs.
            logger.info("job_id=%s stage=inference_dispatch mode=%s", task.analysis_id, task.request.mode.value)
            raw_result: AnalysisResponse = self._pipeline.analyze(
                verified_bytes,
                **analyze_kwargs,
            )
            logger.info(
                "job_id=%s stage=inference_complete elapsed_ms=%d status=%s",
                task.analysis_id,
                int((time.monotonic() - exec_start) * 1000),
                raw_result.status,
            )

            self._store.update_job(
                task.user_id,
                task.analysis_id,
                progress_pct=92,
                progress_stage="Preparing your results",
                models_completed=len([p for p in raw_result.predictions.values() if p.status == "success"]),
                explanations_completed=len([e for e in raw_result.explanations if e.status == "success"]),
            )

            if task.request.save_artifacts:
                try:
                    saved = self._persist_artifacts_to_storage(
                        user_id=task.user_id,
                        analysis_id=task.analysis_id,
                        verified_bytes=verified_bytes,
                        result=raw_result,
                    )
                    logger.info(
                        "job_id=%s stage=artifact_persistence count=%d",
                        task.analysis_id,
                        len(saved),
                    )
                except (ObjectStorageError, StorageQuotaExceededError) as exc:
                    self._record_failure(
                        task,
                        f"Artifact persistence failed: {sanitize_error_message(exc, 'artifact_upload')}",
                    )
                    return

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
                progress_pct=100 if job_status != "failed" else 0,
                progress_stage="Preparing your results" if job_status != "failed" else "Analysis failed",
                models_completed=len([p for p in public_result.predictions.values() if p.status == "success"]),
                models_total=len(public_result.predictions),
                explanations_completed=len([e for e in public_result.explanations if e.status == "success"]),
                explanations_total=len(public_result.explanations),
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

    def _persist_artifacts_to_storage(
        self,
        *,
        user_id: str,
        analysis_id: str,
        verified_bytes: bytes,
        result: AnalysisResponse,
    ) -> list[StoredArtifactRecord]:
        """Upload generated artifacts to ObjectStorage under quota, always cleaning local temp files."""
        outputs_root = Path(self._pipeline.config.outputs_dir)
        prefix = result.request_id
        candidates: list[tuple[Path, str, str, str | None, str | None, str | None]] = []
        cleanup_paths: list[Path] = []
        uploaded_keys: list[str] = []

        try:
            # 1. Temporary normalized PNG
            if result.validation.valid:
                _, norm_img = validate_and_load_image(verified_bytes, config=self._pipeline.config)
                if norm_img is not None:
                    try:
                        tmp_norm = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
                        tmp_norm_path = Path(tmp_norm.name)
                        tmp_norm.close()
                        norm_img.save(tmp_norm_path, format="PNG")
                        cleanup_paths.append(tmp_norm_path)
                        candidates.append(
                            (tmp_norm_path, "normalized_image", "Normalized Input Radiograph", None, None, None)
                        )
                    finally:
                        norm_img.close()

            # 2. Segmentation PNGs emitted by pipeline
            seg_dir = outputs_root / "segmentation"
            seg_specs = [
                (f"{prefix}_combined_mask.png", "segmentation_combined_mask", "Combined Lung Mask"),
                (f"{prefix}_left_mask.png", "segmentation_left_mask", "Left Lung Mask"),
                (f"{prefix}_right_mask.png", "segmentation_right_mask", "Right Lung Mask"),
                (f"{prefix}_lung_focused.png", "segmentation_lung_focused", "Lung-Focused Input"),
                (f"{prefix}_overlay.png", "segmentation_overlay", "Lung Segmentation Overlay"),
            ]
            for filename, kind, label in seg_specs:
                p = seg_dir / filename
                if p.is_file():
                    cleanup_paths.append(p)
                    candidates.append((p, kind, label, None, None, None))

            # 3. XAI PNGs (+ track raw npz for cleanup so local outputs_dir stays clean)
            xai_dir = outputs_root / "xai"
            for exp in result.explanations:
                if exp.status != "success":
                    continue
                mid = exp.model_id.value if hasattr(exp.model_id, "value") else str(exp.model_id)
                tech = exp.technique.value if hasattr(exp.technique, "value") else str(exp.technique)
                base = f"{prefix}_{mid}_{tech}"
                raw_npz = xai_dir / f"{base}_raw.npz"
                if raw_npz.is_file():
                    cleanup_paths.append(raw_npz)

                xai_specs = [
                    (f"{base}_heatmap.png", "xai_heatmap", f"{mid} · {tech} Heatmap"),
                    (f"{base}_overlay.png", "xai_overlay", f"{mid} · {tech} Overlay"),
                ]
                if exp.attribution_type == "signed_contribution":
                    xai_specs.extend(
                        [
                            (f"{base}_positive_overlay.png", "xai_positive_overlay", f"{mid} · {tech} Positive Attribution"),
                            (f"{base}_negative_overlay.png", "xai_negative_overlay", f"{mid} · {tech} Negative Attribution"),
                        ]
                    )
                for filename, kind, label in xai_specs:
                    p = xai_dir / filename
                    if p.is_file():
                        cleanup_paths.append(p)
                        candidates.append((p, kind, label, mid, tech, exp.explained_target_class))

            if not candidates:
                return []

            total_bytes = sum(p.stat().st_size for p, *_ in candidates if p.is_file())
            records: list[StoredArtifactRecord] = []

            with self._quota.reserve(self._store, user_id, total_bytes):
                for local_path, kind, label, mid, tech, target_class in candidates:
                    art_id = f"art_{uuid.uuid4().hex[:10]}"
                    obj_key = build_artifact_key(user_id, analysis_id, art_id, local_path.name)
                    uploaded_size = self._storage.put_file(
                        obj_key, local_path, content_type="image/png"
                    )
                    uploaded_keys.append(obj_key)
                    item = ArtifactItem(
                        artifact_id=art_id,
                        analysis_id=analysis_id,
                        kind=kind,  # type: ignore[arg-type]
                        label=label,
                        model_id=mid,
                        technique=tech,
                        target_class=target_class,
                        media_type="image/png",
                        url=f"{self._settings.api_prefix}/analyses/{analysis_id}/artifacts/{art_id}",
                    )
                    records.append(
                        StoredArtifactRecord(
                            item=item,
                            file_path=Path(obj_key),
                            storage_provider=self._storage.provider_name,
                            size_bytes=uploaded_size,
                        )
                    )
                self._store.save_artifacts(user_id, analysis_id, records)
            return records
        except Exception:
            for key in uploaded_keys:
                safe_delete_object_or_enqueue(
                    self._store,
                    self._storage,
                    key,
                    reason="artifact_persist_rollback",
                )
            raise
        finally:
            for p in cleanup_paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
