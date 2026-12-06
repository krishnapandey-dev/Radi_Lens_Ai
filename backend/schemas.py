"""Pydantic v2 schemas for RadiLens V2 inference inputs, outputs, and metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalysisMode(str, Enum):
    """Supported pipeline orchestration modes (engineering modes, not clinical protocols)."""

    QUICK = "quick"
    DETAILED = "detailed"
    COMPARATIVE = "comparative"


class XAITechnique(str, Enum):
    """Supported post-hoc explainability algorithms."""

    GRADCAM = "gradcam"
    GRADCAM_PLUS = "gradcam_plus"
    LIME = "lime"
    SHAP = "shap"


class PreprocessingSpec(BaseModel):
    """Explicitly documented preprocessing configuration for a classifier."""

    input_size: tuple[int, int] = (224, 224)
    color_mode: Literal["RGB"] = "RGB"
    resize_strategy: Literal["direct_bilinear", "resize_256_center_crop_224"] = "direct_bilinear"
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    provenance: Literal["provisional", "verified_from_training"] = "provisional"
    notes: str = (
        "Checkpoint metadata confirms 224x224 input size (ResNet18, DenseNet121, DaViT-Tiny); "
        "ImageNet mean/std and resize strategy are provisional pending original training script verification."
    )


class CheckpointMetadata(BaseModel):
    """Verified inspection metadata extracted from a PyTorch checkpoint file."""

    model_id: str
    checkpoint_path: str
    file_size_bytes: int
    sha256: str
    weights_only_loaded: bool
    state_dict_format: str
    architecture_label: str | None = None
    timm_model_name: str | None = None
    class_names: list[str]
    class_to_index: dict[str, int]
    input_size: int | None = None
    threshold: float | None = None
    threshold_source: Literal["checkpoint_metadata", "provisional_default"]
    epoch: int | None = None
    val_loss: float | None = None
    val_accuracy: float | None = None
    batch_size: int | None = None
    learning_rate: float | None = None
    weight_dtypes: list[str]
    parameter_count: int
    tensor_count: int
    all_tensors_finite: bool


class ValidationResult(BaseModel):
    """Image decoding and validation summary."""

    valid: bool
    detected_format: str | None = None
    original_width: int | None = None
    original_height: int | None = None
    color_mode: str | None = None
    file_size_bytes: int | None = None
    exif_transposed: bool = False
    error: str | None = None


class ModelPrediction(BaseModel):
    """Structured single-classifier inference result."""

    model_id: str
    architecture: str
    status: Literal["success", "failed"]
    normal_probability: float | None = None
    pneumonia_probability: float | None = None
    predicted_class: str | None = None
    confidence: float | None = None
    applied_threshold: float | None = None
    threshold_source: str | None = None
    threshold_semantics: str = (
        "Predicted class is PNEUMONIA when P(PNEUMONIA) >= applied_threshold, else NORMAL. "
        "Confidence is the predicted class softmax probability, not clinical certainty or severity."
    )
    latency_ms: float | None = None
    model_version: str | None = None
    device: str | None = None
    used_lung_focused_input: bool = False
    preprocessing_config: PreprocessingSpec | None = None
    error: str | None = None


class MaskQualityIndicators(BaseModel):
    """Quality checks on predicted lung segmentation masks."""

    dimensions_valid: bool
    values_finite: bool
    left_lung_coverage: float
    right_lung_coverage: float
    combined_lung_coverage: float
    plausible_coverage: bool
    warnings: list[str] = Field(default_factory=list)


class SegmentationResult(BaseModel):
    """Lung segmentation output metadata and quality indicators."""

    status: Literal["success", "failed", "skipped"]
    architecture: str = "torchxrayvision.baseline_models.chestx_det.PSPNet"
    model_input_size: tuple[int, int] = (512, 512)
    original_size: tuple[int, int] | None = None
    left_lung_supported: bool = True
    right_lung_supported: bool = True
    threshold: float = 0.5
    latency_ms: float | None = None
    quality: MaskQualityIndicators | None = None
    combined_mask_path: str | None = None
    left_mask_path: str | None = None
    right_mask_path: str | None = None
    lung_focused_image_path: str | None = None
    overlay_path: str | None = None
    error: str | None = None


class ExplanationResult(BaseModel):
    """Structured XAI attribution result for one (model_id, technique) pair."""

    model_id: str
    technique: XAITechnique
    status: Literal["success", "failed"]
    explained_target_class: str
    target_class_index: int
    heatmap_shape: tuple[int, int] | None = None
    min_score: float | None = None
    max_score: float | None = None
    mean_abs_score: float | None = None
    execution_time_ms: float | None = None
    heatmap_path: str | None = None
    overlay_path: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)
    attribution_disclaimer: str = (
        "XAI visualizations represent post-hoc model attribution, not clinically confirmed lesion boundaries."
    )
    error: str | None = None


class SeverityResult(BaseModel):
    """Experimental affected-lung area and RALE-inspired severity interface."""

    status: Literal["success", "unavailable", "failed"]
    experimental: bool = True
    methodology: str
    methodology_verified: bool = False
    affected_lung_percentage: float | None = None
    rale_inspired_score_out_of_16: float | None = None
    severity_category: str = "UNAVAILABLE_EXPERIMENTAL"
    candidate_mask_source: str | None = None
    limitations: list[str] = Field(default_factory=list)
    error: str | None = None


class ModelComparison(BaseModel):
    """Cross-model summary reporting agreement/disagreement without inventing ensemble accuracy."""

    models_requested: list[str]
    successful_models: list[str]
    failed_models: dict[str, str] = Field(default_factory=dict)
    unanimous_agreement: bool | None = None
    consensus_prediction: str | None = None
    vote_counts: dict[str, int] = Field(default_factory=dict)
    pneumonia_probability_min: float | None = None
    pneumonia_probability_max: float | None = None
    disagreement_summary: str | None = None
    note: str = (
        "Comparison reports raw model votes and probability spread; no unverified ensemble accuracy "
        "or clinically superior model is claimed."
    )


class AnalysisRequest(BaseModel):
    """Input specification for the unified inference pipeline."""

    mode: AnalysisMode = AnalysisMode.QUICK
    model_ids: list[str] | None = None
    primary_model_id: str = "resnet18"
    explanations: list[XAITechnique] = Field(default_factory=list)
    run_segmentation: bool = True
    use_lung_focused_input: bool = False
    target_class_index: int | None = None
    save_artifacts: bool = True
    is_synthetic_test_input: bool = False
    lime_num_samples: int | None = None
    shap_max_evals: int | None = None


class AnalysisResponse(BaseModel):
    """Complete structured output from RadiLens V2 inference."""

    request_id: str
    mode: AnalysisMode
    status: Literal["success", "partial_success", "failed"]
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    device_used: str
    is_synthetic_test_input: bool = False
    validation: ValidationResult
    segmentation: SegmentationResult | None = None
    predictions: dict[str, ModelPrediction] = Field(default_factory=dict)
    comparison: ModelComparison | None = None
    explanations: list[ExplanationResult] = Field(default_factory=list)
    severity: SeverityResult | None = None
    total_latency_ms: float
    errors: list[str] = Field(default_factory=list)
