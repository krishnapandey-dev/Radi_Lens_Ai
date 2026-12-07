"""FastAPI Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.schemas import AnalysisMode, AnalysisResponse, ModelId, PreprocessingSpec, XAITechnique


JobStatus = Literal["queued", "running", "completed", "partial_success", "failed"]
ReviewStatus = Literal["auto_accepted", "auto_rejected", "pending_review", "approved", "rejected"]
ValidationSource = Literal["auto_policy", "human_reviewer", "pending"]
PatientStatus = Literal["Active", "Archived"]
PatientSex = Literal["F", "M", "Unspecified"]
PatientGender = Literal["Female", "Male", "Other", "Unspecified"]
ReportStatus = Literal["ready", "failed"]

_PATIENT_ID_RE = re.compile(r"^[A-Z]{2,4}-\d{3,6}$")


class ApiErrorResponse(BaseModel):
    """Consistent sanitized error payload."""

    error: str
    detail: str
    code: str


class HealthResponse(BaseModel):
    """Application readiness and worker health status."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    device: str
    queue_depth: int
    max_queue_depth: int
    worker_alive: bool
    models_registered: int
    persistence_mode: Literal["in_memory_development_only", "postgresql"] = "in_memory_development_only"
    storage_provider: Literal["r2", "local"] = "r2"


class AuthMeResponse(BaseModel):
    """Authenticated researcher profile and server-verified reviewer status."""

    user_id: str
    email: str
    display_name: str
    institution: str
    research_role: str
    is_reviewer: bool
    onboarded_at: str | None = None
    auth_source: Literal["supabase_jwt", "local_operator"]


class OnboardingRequest(BaseModel):
    """Research onboarding completion; cannot modify server-assigned reviewer status."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(..., min_length=1, max_length=120)
    institution: str = Field(default="", max_length=160)
    research_role: str = Field(default="", max_length=120)


class ModelMetadataItem(BaseModel):
    """Model metadata sourced strictly from ModelRegistry and local checkpoint inspection."""

    model_id: str
    display_name: str
    architecture_label: str | None = None
    checkpoint_available: bool
    expected_sha256: str
    default_threshold: float
    model_version: str
    preprocessing: PreprocessingSpec
    timm_model_name: str | None = None
    parameter_count: int | None = None
    input_size: int | None = None
    metadata_source: str


class CapabilitiesResponse(BaseModel):
    """Server-supported modes, models, XAI techniques, and hard limits."""

    modes: list[str]
    models: list[str]
    xai_methods: list[str]
    limits: dict[str, int | float | bool]


class PublicUploadResponse(BaseModel):
    """Public-safe upload metadata (never exposes server filesystem paths)."""

    upload_id: str
    original_filename: str
    detected_format: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    review_status: ReviewStatus
    reviewed_sha256: str | None = None
    reviewer_note: str | None = None
    validation_source: ValidationSource = "pending"
    validation_method: str | None = None
    validation_policy_version: str | None = None
    created_at: str
    image_url: str


class OperatorReviewRequest(BaseModel):
    """Server-controlled operator review decision bound to the uploaded image digest."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected"]
    expected_sha256: str = Field(..., min_length=64, max_length=64)
    note: str | None = Field(default=None, max_length=300)


class AnalysisSubmitRequest(BaseModel):
    """Strict public analysis request; rejects trust overrides and preprocessing overrides."""

    model_config = ConfigDict(extra="forbid")

    upload_id: str = Field(..., min_length=4, max_length=64)
    patient_id: str | None = Field(default=None, min_length=3, max_length=32)
    mode: AnalysisMode = AnalysisMode.QUICK
    model_ids: list[ModelId] | None = None
    primary_model_id: ModelId = ModelId.DENSENET121
    explanations: list[XAITechnique] = Field(default_factory=list)
    run_segmentation: bool = True
    use_lung_focused_input: bool = False
    target_class_index: int | None = None
    save_artifacts: bool = True
    compute_attribution_proxy: bool = False
    attribution_proxy_threshold: float = 0.5
    lime_num_samples: int | None = None
    lime_batch_size: int | None = None
    shap_max_evals: int | None = None
    shap_batch_size: int | None = None


class AnalysisJobResponse(BaseModel):
    """Asynchronous analysis job lifecycle and completed result."""

    analysis_id: str
    upload_id: str
    patient_id: str | None = None
    job_status: JobStatus
    submitted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    progress_pct: int = 0
    progress_stage: str | None = None
    models_completed: int = 0
    models_total: int = 0
    explanations_completed: int = 0
    explanations_total: int = 0
    request_config: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    result: AnalysisResponse | None = None


class PaginatedAnalysesResponse(BaseModel):
    """Paginated analysis job list."""

    items: list[AnalysisJobResponse]
    total: int
    limit: int
    offset: int


class ArtifactItem(BaseModel):
    """Protected artifact descriptor translated from internal output files."""

    artifact_id: str
    analysis_id: str
    kind: Literal[
        "normalized_image",
        "segmentation_combined_mask",
        "segmentation_left_mask",
        "segmentation_right_mask",
        "segmentation_lung_focused",
        "segmentation_overlay",
        "xai_heatmap",
        "xai_overlay",
        "xai_positive_overlay",
        "xai_negative_overlay",
    ]
    label: str
    model_id: str | None = None
    technique: str | None = None
    target_class: str | None = None
    media_type: str = "image/png"
    url: str


class ArtifactManifestResponse(BaseModel):
    """Manifest of available protected artifacts for a completed or partial analysis."""

    analysis_id: str
    artifacts: list[ArtifactItem]


class PatientRecord(BaseModel):
    """Pseudonymous patient record with dynamically derived analysis count."""

    patient_id: str
    full_name: str | None = None
    age_years: int | None = None
    gender: PatientGender | None = None
    age_band: str
    sex: PatientSex
    cohort: str | None = None
    notes: str = ""
    status: PatientStatus = "Active"
    created_at: str
    updated_at: str
    analysis_count: int = 0


class PatientCreateRequest(BaseModel):
    """Create a pseudonymous research patient record."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str | None = Field(default=None, min_length=6, max_length=16)
    full_name: str | None = Field(default=None, min_length=1, max_length=120)
    age_years: int | None = Field(default=None, ge=0, le=130)
    gender: PatientGender | None = None
    age_band: str = Field(default="Unspecified", min_length=1, max_length=32)
    sex: PatientSex = "Unspecified"
    cohort: str | None = Field(default=None, max_length=80)
    notes: str = Field(default="", max_length=1000)
    status: PatientStatus = "Active"

    @field_validator("patient_id")
    @classmethod
    def _validate_patient_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().upper()
        if not _PATIENT_ID_RE.match(normalized):
            raise ValueError(
                "Pseudonymous patient_id must match pattern PT-0501 (2-4 letters, hyphen, 3-6 digits)."
            )
        return normalized


class PatientUpdateRequest(BaseModel):
    """Update editable fields or archive/restore a patient record."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=1, max_length=120)
    age_years: int | None = Field(default=None, ge=0, le=130)
    gender: PatientGender | None = None
    age_band: str | None = Field(default=None, min_length=1, max_length=32)
    sex: PatientSex | None = None
    cohort: str | None = Field(default=None, max_length=80)
    notes: str | None = Field(default=None, max_length=1000)
    status: PatientStatus | None = None


class PaginatedPatientsResponse(BaseModel):
    """Paginated patient registry response."""

    items: list[PatientRecord]
    total: int
    limit: int
    offset: int


class ReportRecord(BaseModel):
    """Metadata for a privately stored A4 research PDF report."""

    report_id: str
    analysis_id: str
    patient_id: str | None = None
    status: ReportStatus
    created_at: str
    updated_at: str
    error: str | None = None
    pdf_url: str


class ReportCreateRequest(BaseModel):
    """Request generation (or reuse) of a PDF report for a stored analysis."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(..., min_length=4, max_length=64)
    force_regenerate: bool = False


class PaginatedReportsResponse(BaseModel):
    """Paginated report list."""

    items: list[ReportRecord]
    total: int
    limit: int
    offset: int


class NotificationRecord(BaseModel):
    """Operational notification tied to an actual backend event."""

    notification_id: str
    kind: Literal["completed", "partial", "failed", "report", "patient"]
    title: str
    message: str
    timestamp: str
    read: bool = False
    related_id: str | None = None
    link_to: str | None = None


class NotificationListResponse(BaseModel):
    """Paginated notifications plus unread count."""

    items: list[NotificationRecord]
    total: int
    unread_count: int
    limit: int
    offset: int


class NotificationUpdateRequest(BaseModel):
    """Update read/unread state of a notification."""

    model_config = ConfigDict(extra="forbid")

    read: bool


class ActivityEventRecord(BaseModel):
    """Audit event generated from actual API operations."""

    event_id: str
    timestamp_utc: str
    event: str
    context: str
    status: Literal["Completed", "Saved", "Verified", "Failed"]


class PaginatedActivityResponse(BaseModel):
    """Paginated activity audit log."""

    items: list[ActivityEventRecord]
    total: int
    limit: int
    offset: int


class SettingsState(BaseModel):
    """Individual research workspace profile and validated Studio defaults."""

    display_name: str
    email: str
    institution: str
    research_role: str
    default_mode: AnalysisMode
    preferred_model: ModelId
    default_xai: XAITechnique
    notify_analysis_complete: bool
    notify_disagreement: bool
    notify_report_ready: bool
    persistence_note: str = (
        "Persisted in PostgreSQL when DATABASE_URL is configured; development-only in-memory otherwise."
    )

    @model_validator(mode="after")
    def _validate_defaults(self) -> "SettingsState":
        if self.default_mode == AnalysisMode.QUICK and self.default_xai != XAITechnique.GRADCAM:
            raise ValueError(
                "Incompatible defaults: Quick mode only supports 'gradcam' as default_xai."
            )
        return self


class SettingsUpdateRequest(BaseModel):
    """Partial update for workspace profile and Studio defaults."""

    model_config = ConfigDict(extra="forbid")

    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    email: str | None = Field(default=None, min_length=3, max_length=160)
    institution: str | None = Field(default=None, min_length=1, max_length=160)
    research_role: str | None = Field(default=None, min_length=1, max_length=120)
    default_mode: AnalysisMode | None = None
    preferred_model: ModelId | None = None
    default_xai: XAITechnique | None = None
    notify_analysis_complete: bool | None = None
    notify_disagreement: bool | None = None
    notify_report_ready: bool | None = None


class ActivitySeriesPoint(BaseModel):
    date: str
    total: int
    completed: int
    partial_success: int
    failed: int


class UsageCountItem(BaseModel):
    key: str
    count: int


class DashboardResponse(BaseModel):
    """Overview metrics computed exclusively from stored application records."""

    total_patients: int
    active_patients: int
    total_analyses: int
    completed_analyses: int
    partial_analyses: int
    failed_analyses: int
    in_progress_analyses: int
    pneumonia_flagged_analyses: int
    reports_generated: int
    recent_analyses: list[AnalysisJobResponse]
    activity_series: list[ActivitySeriesPoint]
    model_usage: list[UsageCountItem]
    empty: bool


class AnalyticsResponse(BaseModel):
    """Operational telemetry computed exclusively from stored analyses (no fabricated accuracy)."""

    total_analyses: int
    status_breakdown: dict[str, int]
    median_latency_ms: float | None
    agreement_rate_pct: float | None
    xai_success_rate_pct: float | None
    model_usage: list[UsageCountItem]
    xai_usage: list[UsageCountItem]
    prediction_distribution: dict[str, int]
    activity_series: list[ActivitySeriesPoint]
    evaluation_metrics_available: bool = False
    evaluation_metrics_notice: str = (
        "Ground-truth accuracy, sensitivity, specificity, and ROC-AUC are unavailable because clinical labels are not collected."
    )
    empty: bool


class StorageUsageResponse(BaseModel):
    """Real filesystem usage metrics within RadiLens private working directories."""

    upload_files: int
    upload_bytes: int
    artifact_files: int
    artifact_bytes: int
    report_files: int
    report_bytes: int
    total_bytes: int
    per_user_budget_bytes: int = 250 * 1024 * 1024
    global_budget_bytes: int = 8 * 1024 * 1024 * 1024
    global_used_bytes: int = 0
    storage_provider: Literal["r2", "local"] = "r2"
    persistence_mode: Literal["in_memory_development_only", "postgresql"] = "in_memory_development_only"
    persistence_warning: str = (
        "Owner-scoped object storage metrics. Application quotas reduce billing risk but do not guarantee a provider-level spending cap."
    )
