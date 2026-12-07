"""FastAPI Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas import AnalysisMode, AnalysisResponse, ModelId, PreprocessingSpec, XAITechnique


JobStatus = Literal["queued", "running", "completed", "partial_success", "failed"]
ReviewStatus = Literal["pending_review", "approved", "rejected"]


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
    job_status: JobStatus
    submitted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    result: AnalysisResponse | None = None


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
