"""Owner-scoped Dashboard, Analytics, Storage Usage, and bounded Research Export."""

from __future__ import annotations

from collections import defaultdict
import json
import statistics
import tempfile
import zipfile

from backend.api.config import ApiSettings
from backend.api.object_storage import (
    ObjectStorage,
    StorageQuotaExceededError,
)
from backend.api.schemas import (
    ActivitySeriesPoint,
    AnalyticsResponse,
    AnalysisJobResponse,
    DashboardResponse,
    StorageUsageResponse,
    UsageCountItem,
)
from backend.api.storage import StateRepository


def _build_activity_series(jobs: list[AnalysisJobResponse]) -> list[ActivitySeriesPoint]:
    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "completed": 0, "partial_success": 0, "failed": 0}
    )
    for job in jobs:
        day = job.submitted_at[:10]
        buckets[day]["total"] += 1
        if job.job_status == "completed":
            buckets[day]["completed"] += 1
        elif job.job_status == "partial_success":
            buckets[day]["partial_success"] += 1
        elif job.job_status == "failed":
            buckets[day]["failed"] += 1
    return [
        ActivitySeriesPoint(
            date=day,
            total=counts["total"],
            completed=counts["completed"],
            partial_success=counts["partial_success"],
            failed=counts["failed"],
        )
        for day, counts in sorted(buckets.items())
    ]


def _filter_jobs(
    jobs: list[AnalysisJobResponse],
    *,
    date_from: str | None = None,
    date_to: str | None = None,
    model_id: str | None = None,
) -> list[AnalysisJobResponse]:
    filtered: list[AnalysisJobResponse] = []
    for job in jobs:
        day = job.submitted_at[:10]
        if date_from and day < date_from[:10]:
            continue
        if date_to and day > date_to[:10]:
            continue
        if model_id:
            models_in_job = set(job.result.predictions.keys()) if job.result else set()
            req_models = set(job.request_config.get("model_ids") or [])
            if job.request_config.get("primary_model_id"):
                req_models.add(job.request_config["primary_model_id"])
            if model_id not in models_in_job and model_id not in req_models:
                continue
        filtered.append(job)
    return filtered


def compute_dashboard_summary(store: StateRepository, user_id: str) -> DashboardResponse:
    patients = store.list_patients(user_id)
    jobs = store.list_jobs(user_id)
    reports = store.list_reports(user_id)

    model_counts: dict[str, int] = defaultdict(int)
    pneumonia_flagged = 0
    for job in jobs:
        if job.result is None:
            continue
        flagged = any(p.predicted_class == "PNEUMONIA" for p in job.result.predictions.values())
        if flagged:
            pneumonia_flagged += 1
        for mid in job.result.predictions.keys():
            model_counts[mid] += 1

    return DashboardResponse(
        total_patients=len(patients),
        active_patients=sum(1 for p in patients if p.status == "Active"),
        total_analyses=len(jobs),
        completed_analyses=sum(1 for j in jobs if j.job_status == "completed"),
        partial_analyses=sum(1 for j in jobs if j.job_status == "partial_success"),
        failed_analyses=sum(1 for j in jobs if j.job_status == "failed"),
        in_progress_analyses=sum(1 for j in jobs if j.job_status in ("queued", "running")),
        pneumonia_flagged_analyses=pneumonia_flagged,
        reports_generated=sum(1 for r in reports if r.report.status == "ready"),
        recent_analyses=jobs[:5],
        activity_series=_build_activity_series(jobs),
        model_usage=[
            UsageCountItem(key=k, count=v)
            for k, v in sorted(model_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        empty=len(jobs) == 0 and len(patients) == 0,
    )


def compute_analytics_summary(
    store: StateRepository,
    user_id: str,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
    model_id: str | None = None,
) -> AnalyticsResponse:
    jobs = _filter_jobs(
        store.list_jobs(user_id),
        date_from=date_from,
        date_to=date_to,
        model_id=model_id,
    )
    if not jobs:
        return AnalyticsResponse(
            total_analyses=0,
            status_breakdown={},
            median_latency_ms=None,
            agreement_rate_pct=None,
            xai_success_rate_pct=None,
            model_usage=[],
            xai_usage=[],
            prediction_distribution={},
            activity_series=[],
            empty=True,
        )

    status_counts: dict[str, int] = defaultdict(int)
    model_counts: dict[str, int] = defaultdict(int)
    xai_counts: dict[str, int] = defaultdict(int)
    pred_dist: dict[str, int] = defaultdict(int)
    latencies: list[float] = []
    comp_total = 0
    comp_unanimous = 0
    xai_total = 0
    xai_ok = 0

    for job in jobs:
        status_counts[job.job_status] += 1
        if job.result is None:
            if job.job_status == "failed":
                pred_dist["BLOCKED"] += 1
            continue

        latencies.append(job.result.total_latency_ms)
        for mid, pred in job.result.predictions.items():
            model_counts[mid] += 1
            if pred.predicted_class:
                pred_dist[pred.predicted_class] += 1

        if not job.result.predictions and job.job_status == "failed":
            pred_dist["BLOCKED"] += 1

        if job.result.comparison is not None:
            comp_total += 1
            if job.result.comparison.unanimous_agreement is True:
                comp_unanimous += 1

        for exp in job.result.explanations:
            tech = exp.technique.value if hasattr(exp.technique, "value") else str(exp.technique)
            xai_counts[tech] += 1
            xai_total += 1
            if exp.status == "success":
                xai_ok += 1

    median_latency = round(float(statistics.median(latencies)), 2) if latencies else None
    agreement_pct = round((comp_unanimous / comp_total) * 100.0, 1) if comp_total > 0 else None
    xai_pct = round((xai_ok / xai_total) * 100.0, 1) if xai_total > 0 else None

    return AnalyticsResponse(
        total_analyses=len(jobs),
        status_breakdown=dict(status_counts),
        median_latency_ms=median_latency,
        agreement_rate_pct=agreement_pct,
        xai_success_rate_pct=xai_pct,
        model_usage=[
            UsageCountItem(key=k, count=v)
            for k, v in sorted(model_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        xai_usage=[
            UsageCountItem(key=k, count=v)
            for k, v in sorted(xai_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        prediction_distribution=dict(pred_dist),
        activity_series=_build_activity_series(jobs),
        empty=False,
    )


def compute_storage_usage(
    store: StateRepository,
    user_id: str,
    settings: ApiSettings,
    storage_provider: str,
) -> StorageUsageResponse:
    """Compute owner-scoped consumption strictly from persisted object metadata."""
    uploads = store.list_uploads(user_id)
    artifacts = store.list_artifacts_for_user(user_id)
    reports = [r for r in store.list_reports(user_id) if r.report.status == "ready"]

    u_bytes = sum(u.size_bytes for u in uploads)
    a_bytes = sum(a.size_bytes for a in artifacts)
    r_bytes = sum(r.size_bytes for r in reports)
    user_total, global_total = store.get_storage_totals(user_id)

    return StorageUsageResponse(
        upload_files=len(uploads),
        upload_bytes=u_bytes,
        artifact_files=len(artifacts),
        artifact_bytes=a_bytes,
        report_files=len(reports),
        report_bytes=r_bytes,
        total_bytes=user_total,
        per_user_budget_bytes=settings.per_user_storage_budget_bytes,
        global_budget_bytes=settings.global_storage_budget_bytes,
        global_used_bytes=global_total,
        storage_provider=storage_provider,  # type: ignore[arg-type]
        persistence_mode=store.persistence_mode,
    )


def build_research_export_spool(
    *,
    store: StateRepository,
    storage: ObjectStorage,
    user_id: str,
    settings: ApiSettings,
) -> tempfile.SpooledTemporaryFile:
    """Build a bounded owner-isolated ZIP archive spooled to disk above 8 MiB (RAM-safe)."""
    uploads = store.list_uploads(user_id)
    jobs = store.list_jobs(user_id)
    reports = store.list_reports(user_id)
    artifacts = store.list_artifacts_for_user(user_id)

    payload = {
        "user_id": user_id,
        "patients": [p.model_dump(mode="json") for p in store.list_patients(user_id)],
        "uploads": [u.to_public(settings.api_prefix).model_dump(mode="json") for u in uploads],
        "analyses": [j.model_dump(mode="json") for j in jobs],
        "reports": [r.report.model_dump(mode="json") for r in reports],
        "settings": store.get_settings(user_id).model_dump(mode="json"),
        "activity": [a.model_dump(mode="json") for a in store.list_activity(user_id)],
    }

    spool = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    accumulated_bytes = 0
    max_export = settings.max_export_bytes

    def _check_budget(delta: int) -> None:
        nonlocal accumulated_bytes
        accumulated_bytes += delta
        if accumulated_bytes > max_export:
            raise StorageQuotaExceededError(
                f"Research export exceeds maximum allowed size ({max_export} bytes)."
            )

    try:
        with zipfile.ZipFile(spool, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            meta_bytes = json.dumps(payload, indent=2).encode("utf-8")
            _check_budget(len(meta_bytes))
            zf.writestr("research_records.json", meta_bytes)

            for up in uploads:
                _check_budget(up.size_bytes)
                if storage.exists(str(up.stored_path)):
                    ext = "jpg" if up.detected_format == "JPEG" else "png"
                    zf.writestr(
                        f"uploads/{up.upload_id}.{ext}",
                        storage.get_bytes(str(up.stored_path)),
                    )

            for art in artifacts:
                _check_budget(art.size_bytes)
                if storage.exists(str(art.file_path)):
                    zf.writestr(
                        f"artifacts/{art.item.analysis_id}/{art.item.artifact_id}.png",
                        storage.get_bytes(str(art.file_path)),
                    )

            for rep in reports:
                if rep.report.status == "ready" and storage.exists(str(rep.file_path)):
                    _check_budget(rep.size_bytes)
                    zf.writestr(
                        f"reports/{rep.report.report_id}.pdf",
                        storage.get_bytes(str(rep.file_path)),
                    )

        spool.seek(0)
        return spool
    except Exception:
        spool.close()
        raise
