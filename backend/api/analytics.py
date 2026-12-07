"""Owner-scoped Dashboard, Analytics (exact median), Storage Usage, and Research Export helpers."""

from __future__ import annotations

from collections import defaultdict
import io
import json
from pathlib import Path
import statistics
import zipfile

from backend.api.config import ApiSettings
from backend.api.schemas import (
    ActivitySeriesPoint,
    AnalyticsResponse,
    AnalysisJobResponse,
    DashboardResponse,
    StorageUsageResponse,
    UsageCountItem,
)
from backend.api.security import is_path_within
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
    outputs_dir: Path,
) -> StorageUsageResponse:
    """Calculate storage usage strictly from owner-scoped file records (no global dir scanning)."""
    uploads_root = Path(settings.uploads_dir)
    reports_root = Path(settings.reports_dir)
    outputs_root = Path(outputs_dir)

    u_count = 0
    u_bytes = 0
    for rec in store.list_uploads(user_id):
        if is_path_within(rec.stored_path, uploads_root) and rec.stored_path.is_file():
            u_count += 1
            u_bytes += rec.stored_path.stat().st_size

    a_count = 0
    a_bytes = 0
    seen_art_paths: set[Path] = set()
    for art in store.list_artifacts_for_user(user_id):
        resolved = art.file_path.resolve()
        if resolved in seen_art_paths:
            continue
        if is_path_within(art.file_path, outputs_root) and art.file_path.is_file():
            seen_art_paths.add(resolved)
            a_count += 1
            a_bytes += art.file_path.stat().st_size

    r_count = 0
    r_bytes = 0
    for rep in store.list_reports(user_id):
        if (
            rep.report.status == "ready"
            and is_path_within(rep.file_path, reports_root)
            and rep.file_path.is_file()
        ):
            r_count += 1
            r_bytes += rep.file_path.stat().st_size

    return StorageUsageResponse(
        upload_files=u_count,
        upload_bytes=u_bytes,
        artifact_files=a_count,
        artifact_bytes=a_bytes,
        report_files=r_count,
        report_bytes=r_bytes,
        total_bytes=u_bytes + a_bytes + r_bytes,
        persistence_mode=store.persistence_mode,
    )


def build_research_export_zip(
    *,
    store: StateRepository,
    user_id: str,
    settings: ApiSettings,
    outputs_dir: Path,
) -> bytes:
    """Create a protected owner-isolated ZIP archive (excludes credentials, weights, and other users)."""
    jobs = store.list_jobs(user_id)
    reports = store.list_reports(user_id)
    payload = {
        "user_id": user_id,
        "patients": [p.model_dump(mode="json") for p in store.list_patients(user_id)],
        "analyses": [j.model_dump(mode="json") for j in jobs],
        "reports": [r.report.model_dump(mode="json") for r in reports],
        "settings": store.get_settings(user_id).model_dump(mode="json"),
        "activity": [a.model_dump(mode="json") for a in store.list_activity(user_id)],
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("research_records.json", json.dumps(payload, indent=2))

        outputs_root = Path(outputs_dir)
        for job in jobs:
            for art in store.get_artifacts(user_id, job.analysis_id):
                if art.file_path.is_file() and is_path_within(art.file_path, outputs_root):
                    zf.write(
                        art.file_path,
                        arcname=f"artifacts/{job.analysis_id}/{art.item.artifact_id}_{art.file_path.name}",
                    )

        reports_root = Path(settings.reports_dir)
        for rep in reports:
            if (
                rep.report.status == "ready"
                and rep.file_path.is_file()
                and is_path_within(rep.file_path, reports_root)
            ):
                zf.write(rep.file_path, arcname=f"reports/{rep.report.report_id}.pdf")

    return buf.getvalue()
