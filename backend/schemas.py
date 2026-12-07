"""Pydantic v2 schemas with strict request validation, spatial geometry, and signed XAI outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ModelId(str, Enum):
    """Supported pneumonia classifier identifiers."""

    RESNET18 = "resnet18"
    DENSENET121 = "densenet121"
    VGG16 = "vgg16"
    DAVIT_TINY = "davit_tiny"


class AnalysisMode(str, Enum):
    """Supported pipeline orchestration modes (engineering modes, not clinical protocols)."""

    QUICK = "quick"
    DETAILED = "detailed"
    COMPARATIVE = "comparative"
    DEEP = "deep"


class XAITechnique(str, Enum):
    """Supported post-hoc explainability algorithms."""

    GRADCAM = "gradcam"
    GRADCAM_PLUS = "gradcam_plus"
    LIME = "lime"
    SHAP = "shap"


class SuitabilityOutcome(str, Enum):
    """Input radiographic suitability and technical quality outcome."""

    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    UNCERTAIN = "UNCERTAIN"


class PreprocessingSpec(BaseModel):
    """Explicitly documented preprocessing configuration for a classifier."""

    model_config = ConfigDict(extra="forbid")

    input_size: tuple[int, int] = (224, 224)
    color_mode: Literal["RGB"] = "RGB"
    resize_strategy: Literal["direct_bilinear", "resize_256_center_crop_224"] = "direct_bilinear"
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    provenance: Literal["provisional", "verified_from_training", "research_override"] = "provisional"
    notes: str = (
        "Checkpoint metadata confirms 224x224 input size (ResNet18, DenseNet121, DaViT-Tiny); "
        "ImageNet mean/std and resize strategy are provisional pending original training script verification."
    )

    @field_validator("input_size")
    @classmethod
    def _validate_input_size(cls, v: tuple[int, int]) -> tuple[int, int]:
        h, w = v
        if h <= 0 or w <= 0:
            raise ValueError(f"Preprocessing input_size dimensions must be positive, got {v}.")
        return v

    @field_validator("normalize_mean")
    @classmethod
    def _validate_normalize_mean(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if not all(math.isfinite(x) for x in v):
            raise ValueError(f"normalize_mean values must be finite, got {v}.")
        return v

    @field_validator("normalize_std")
    @classmethod
    def _validate_normalize_std(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if not all(math.isfinite(x) and x > 0.0 for x in v):
            raise ValueError(
                f"normalize_std values must be finite and strictly positive, got {v}."
            )
        return v


class SpatialTransform(BaseModel):
    """Exact forward and inverse geometric mapping between original image and classifier input."""

    encoded_width: int
    encoded_height: int
    exif_transposed: bool = False
    normalized_width: int
    normalized_height: int
    resize_strategy: str
    resized_width: int
    resized_height: int
    scale_x: float
    scale_y: float
    crop_box: tuple[int, int, int, int]  # (left, top, right, bottom) in resized coordinates
    padding_box: tuple[int, int, int, int] = (0, 0, 0, 0)  # (left, top, right, bottom)
    classifier_width: int
    classifier_height: int
    observed_region_in_normalized: tuple[float, float, float, float]  # (x0, y0, x1, y1) in normalized coords
    observed_area_fraction: float


class CheckpointMetadata(BaseModel):
    """Verified inspection metadata extracted from checkpoint and instantiated PyTorch model."""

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
    parameter_count: int  # Total instantiated nn.Module parameters (excluding non-param buffers)
    trainable_parameter_count: int | None = None
    registered_buffer_elements: int | None = None
    state_dict_tensor_elements: int | None = None
    tensor_count: int
    all_tensors_finite: bool


class ValidationResult(BaseModel):
    """Secure image decoding and validation summary."""

    valid: bool
    detected_format: str | None = None
    encoded_width: int | None = None
    encoded_height: int | None = None
    original_width: int | None = None
    original_height: int | None = None
    color_mode: str | None = None
    file_size_bytes: int | None = None
    exif_transposed: bool = False
    error: str | None = None


class SuitabilityResult(BaseModel):
    """Input technical quality and chest X-ray suitability assessment."""

    outcome: SuitabilityOutcome
    permitted_to_proceed: bool
    assessment_method: str
    verifier_model_version: str | None = None
    verifier_weight_source: str | None = None
    verifier_license: str | None = None
    verifier_scores: dict[str, float] | None = None
    original_dimensions: tuple[int, int] | None = None
    assessment_dimensions: tuple[int, int] | None = None
    downsampled_for_assessment: bool = False
    reasons: list[str] = Field(default_factory=list)
    technical_metrics: dict[str, float] = Field(default_factory=dict)
    radiographic_verification_status: str = "UNVERIFIED_TECHNICAL_HEURISTICS_ONLY"
    limitations: list[str] = Field(default_factory=list)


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
    actual_input_used: str = "original_image"
    preprocessing_config: PreprocessingSpec | None = None
    error: str | None = None


class MaskQualityIndicators(BaseModel):
    """Provisional technical quality indicators on predicted lung segmentation masks."""

    dimensions_valid: bool
    values_finite: bool
    binary_valid: bool
    non_empty: bool
    left_lung_present: bool
    right_lung_present: bool
    left_lung_coverage: float
    right_lung_coverage: float
    combined_lung_coverage: float
    lung_overlap_ratio: float
    plausible_coverage: bool
    plausible_geometry: bool
    threshold_provenance: str = (
        "Provisional technical indicators (combined 5%-85%, overlap <=20%), not clinically validated criteria."
    )
    warnings: list[str] = Field(default_factory=list)


class SegmentationResult(BaseModel):
    """Lung segmentation output metadata and quality gating status."""

    status: Literal["success", "degraded", "failed", "skipped"]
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


class UploadValidationDecision(BaseModel):
    """Server-side automatic upload validation decision bound to exact SHA-256 digest."""

    accepted: bool
    review_status: Literal["auto_accepted", "auto_rejected"]
    validation_source: Literal["auto_policy"] = "auto_policy"
    method: str
    policy_version: str
    validated_sha256: str
    user_message: str
    reasons: list[str] = Field(default_factory=list)
    checks: dict[str, Any] = Field(default_factory=dict)


class RegionalLungAttribution(BaseModel):
    """Numerical XAI attribution distribution across verified anatomical lung regions."""

    status: Literal["success", "unavailable", "failed"] = "success"
    model_id: str
    technique: XAITechnique
    explained_target_class: str
    attribution_type: Literal["non_negative_activation", "signed_contribution"]
    anatomical_orientation: str = (
        "radiological_frontal (image_left=patient_right, image_right=patient_left)"
    )
    left_lung_contribution_fraction: float | None = None
    right_lung_contribution_fraction: float | None = None
    left_upper_contribution_fraction: float | None = None
    left_lower_contribution_fraction: float | None = None
    right_upper_contribution_fraction: float | None = None
    right_lower_contribution_fraction: float | None = None
    highest_attribution_region: str | None = None
    inside_lung_fraction: float | None = None
    outside_lung_fraction: float | None = None
    combined_lung_attention_coverage: float | None = None
    left_lung_attention_coverage: float | None = None
    right_lung_attention_coverage: float | None = None
    left_upper_attention_coverage: float | None = None
    left_lower_attention_coverage: float | None = None
    right_upper_attention_coverage: float | None = None
    right_lower_attention_coverage: float | None = None
    has_negative_evidence: bool = False
    left_lung_negative_fraction: float | None = None
    right_lung_negative_fraction: float | None = None
    unavailable_reason: str | None = None
    disclaimer: str = (
        "Regional values measure AI model attribution contribution within anatomical lung masks, "
        "not regional pneumonia probabilities or confirmed affected lung area."
    )


class ExplanationResult(BaseModel):
    """Structured XAI attribution result for one (model_id, technique) pair."""

    model_id: str
    technique: XAITechnique
    status: Literal["success", "failed"]
    explained_target_class: str
    target_class_index: int
    model_version: str | None = None
    preprocessing_provenance: str | None = None
    attribution_type: Literal["non_negative_activation", "signed_contribution"] = "non_negative_activation"
    heatmap_shape: tuple[int, int] | None = None
    min_score: float | None = None
    max_score: float | None = None
    mean_abs_score: float | None = None
    execution_time_ms: float | None = None
    heatmap_path: str | None = None
    overlay_path: str | None = None
    positive_map_path: str | None = None
    negative_map_path: str | None = None
    raw_artifact_path: str | None = None
    artifact_uri: str | None = None
    geometry: SpatialTransform | None = None
    observed_region_coverage: float | None = None
    surrogate_fidelity: dict[str, float] | None = None
    quality_metrics: dict[str, Any] | None = None
    regional_attribution: RegionalLungAttribution | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)
    scientific_limitations: list[str] = Field(default_factory=list)
    attribution_disclaimer: str = (
        "XAI visualizations represent post-hoc model attribution, not clinically confirmed lesion boundaries."
    )
    error: str | None = None


class AttributionCoverageProxyResult(BaseModel):
    """Optional unvalidated research proxy measuring thresholded attribution inside lung masks."""

    experimental: bool = True
    methodology_verified: bool = False
    model_id: str
    technique: XAITechnique
    target_class: str
    normalization: str
    threshold: float
    attribution_lung_coverage_fraction: float
    disclaimer: str = (
        "Experimental attribution-coverage proxy only; NOT confirmed pneumonia lesion extent or clinical severity."
    )


class RegionalExtentBreakdown(BaseModel):
    """Per-region pneumonia-target attention coverage and 0-4 extent points."""

    region_name: str
    highlighted_pixels: int
    total_pixels: int
    attention_coverage_percentage: float
    extent_score: int


class RaleInspiredExtentResult(BaseModel):
    """Experimental RALE-inspired attribution-based extent assessment (0-16).

    Versioned adaptation inspired by Warren et al. (2018) RALE and RadiLens project draft
    Section 3.2.6 / Table 4.4. Not original clinical RALE (0-48) and not clinically validated.
    """

    status: Literal["success", "unavailable", "failed"] = "unavailable"
    experimental: bool = True
    methodology_verified: bool = False
    methodology_version: str = "rale_inspired_attribution_extent_v1"
    reference_citation: str = (
        "Adaptation inspired by Warren et al. (2018), Thorax (original RALE 0-48), "
        "and RadiLens draft Section 3.2.6 / Table 4.4 (0-16 extent-only framework)."
    )
    total_extent_score: int | None = None
    max_extent_score: int = 16
    overall_attention_coverage_percentage: float | None = None
    attention_extent_level: str | None = None
    regional_scores: list[RegionalExtentBreakdown] = Field(default_factory=list)
    source_classifier: str | None = None
    target_class: str = "PNEUMONIA"
    technique: XAITechnique = XAITechnique.GRADCAM
    attribution_threshold: float = 0.5
    model_disagreement_present: bool = False
    provenance_note: str | None = None
    unavailable_reason: str | None = None
    limitations: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Experimental AI-derived assessment, not a validated clinical severity score. "
        "Please consult a medical professional."
    )


class SeverityResult(BaseModel):
    """Experimental affected-lung area and RALE-inspired severity interface."""

    status: Literal["success", "unavailable", "failed"]
    experimental: bool = True
    methodology: str
    methodology_verified: bool = False
    affected_lung_percentage: float | None = None
    rale_inspired_score_out_of_16: float | None = None
    rale_inspired_extent: RaleInspiredExtentResult | None = None
    severity_category: str = "UNAVAILABLE_EXPERIMENTAL"
    candidate_mask_source: str | None = None
    attribution_proxy: AttributionCoverageProxyResult | None = None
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
    """Strictly validated input specification for the unified inference pipeline."""

    model_config = ConfigDict(extra="forbid")

    mode: AnalysisMode = AnalysisMode.QUICK
    model_ids: list[ModelId] | None = None
    primary_model_id: ModelId = ModelId.RESNET18
    explanations: list[XAITechnique] = Field(default_factory=list)
    run_segmentation: bool = True
    use_lung_focused_input: bool = False
    target_class_index: int | None = None
    save_artifacts: bool = True
    is_synthetic_test_input: bool = False
    lime_num_samples: int | None = None
    lime_batch_size: int | None = None
    shap_max_evals: int | None = None
    shap_batch_size: int | None = None
    preprocessing_override: dict[ModelId, PreprocessingSpec] | None = None
    compute_attribution_proxy: bool = False
    attribution_proxy_threshold: float = 0.5

    @field_validator(
        "target_class_index",
        "lime_num_samples",
        "lime_batch_size",
        "shap_max_evals",
        "shap_batch_size",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_int(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Boolean value is not valid for integer parameter.")
        return v

    @field_validator("target_class_index")
    @classmethod
    def _validate_target_class_index(cls, v: int | None) -> int | None:
        if v is not None and v not in (0, 1):
            raise ValueError(
                f"target_class_index must be 0 (NORMAL) or 1 (PNEUMONIA), got {v}."
            )
        return v

    @field_validator("lime_num_samples", "lime_batch_size", "shap_max_evals", "shap_batch_size")
    @classmethod
    def _validate_positive_ints(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"Numeric workload parameter must be positive, got {v}.")
        return v

    @field_validator("attribution_proxy_threshold")
    @classmethod
    def _validate_proxy_threshold(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError("attribution_proxy_threshold must be strictly between 0 and 1.")
        return v

    @field_validator("model_ids")
    @classmethod
    def _validate_model_ids(cls, v: list[ModelId] | None) -> list[ModelId] | None:
        if v is None:
            return None
        if len(v) == 0:
            raise ValueError("model_ids cannot be an empty list; omit it or select at least one model.")
        if len(set(v)) != len(v):
            raise ValueError("Duplicate model identifiers in model_ids are not permitted.")
        return v

    @field_validator("explanations")
    @classmethod
    def _validate_explanations(cls, v: list[XAITechnique]) -> list[XAITechnique]:
        if len(set(v)) != len(v):
            raise ValueError("Duplicate XAI techniques in explanations are not permitted.")
        return v

    @field_validator("preprocessing_override")
    @classmethod
    def _validate_preprocessing_override(
        cls, v: dict[ModelId, PreprocessingSpec] | None
    ) -> dict[ModelId, PreprocessingSpec] | None:
        if v is None:
            return None
        if len(v) == 0:
            raise ValueError("preprocessing_override cannot be an empty mapping.")
        for mid, spec in v.items():
            if spec.provenance == "verified_from_training":
                raise ValueError(
                    f"Callers cannot assign verified_from_training provenance to override for '{mid.value}'."
                )
        return v

    @model_validator(mode="after")
    def _validate_mode_and_consistency(self) -> "AnalysisRequest":
        if self.use_lung_focused_input and not self.run_segmentation:
            raise ValueError(
                "Contradictory request: use_lung_focused_input=True requires run_segmentation=True."
            )

        if self.mode == AnalysisMode.QUICK:
            if self.compute_attribution_proxy:
                raise ValueError("Quick mode does not support compute_attribution_proxy.")
            if self.model_ids is not None and len(self.model_ids) != 1:
                raise ValueError(
                    "Quick mode executes a single classifier; provide at most one model in model_ids or use comparative mode."
                )
            disallowed = [t.value for t in self.explanations if t != XAITechnique.GRADCAM]
            if disallowed:
                raise ValueError(
                    f"Quick mode supports only optional gradcam explanations; incompatible techniques requested: {disallowed}."
                )

        if self.mode == AnalysisMode.DETAILED:
            if self.model_ids is not None and len(self.model_ids) != 1:
                raise ValueError(
                    "Detailed mode analyzes a single classifier; provide one model or use comparative mode."
                )

        if self.mode == AnalysisMode.COMPARATIVE:
            if self.model_ids is not None and len(self.model_ids) < 2:
                raise ValueError(
                    "Comparative mode requires at least two classifiers when model_ids is specified."
                )

        return self


class AnalysisResponse(BaseModel):
    """Complete structured output from RadiLens V2 inference."""

    request_id: str
    mode: AnalysisMode
    status: Literal["success", "partial_success", "failed"]
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    device_used: str
    is_synthetic_test_input: bool = False
    unvalidated_research_output: bool = False
    validation: ValidationResult
    suitability: SuitabilityResult | None = None
    segmentation: SegmentationResult | None = None
    segmentation_fallback_applied: bool = False
    predictions: dict[str, ModelPrediction] = Field(default_factory=dict)
    comparison: ModelComparison | None = None
    explanations: list[ExplanationResult] = Field(default_factory=list)
    severity: SeverityResult | None = None
    operations_summary: dict[str, list[str]] = Field(default_factory=dict)
    total_latency_ms: float
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
