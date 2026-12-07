"""Experimental affected-lung area, attribution proxy, and pluggable RALE-inspired severity interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from backend.ml.geometry import inverse_map_to_original
from backend.ml.regional_attribution import partition_lung_quadrants
from backend.schemas import (
    AttributionCoverageProxyResult,
    RaleInspiredExtentResult,
    RegionalExtentBreakdown,
    SeverityResult,
    SpatialTransform,
    XAITechnique,
)


DEFAULT_LIMITATIONS = [
    "Original training-time RALE quadrant/opacity methodology is not present in the workspace (V1 mapped confidence buckets, not radiographic lesion extent).",
    "Severity is never estimated from classifier softmax confidence.",
    "Post-hoc XAI heatmaps (Grad-CAM, LIME, SHAP) are model attributions, not confirmed pneumonia lesions.",
    "Experimental affected-area percentages require a caller-supplied candidate region mask and validated high-quality lung mask.",
]


class SeverityMethodology(Protocol):
    """Pluggable interface for future verified radiographic severity scoring."""

    name: str
    verified: bool

    def evaluate(
        self,
        combined_lung_mask: np.ndarray | None,
        candidate_region_mask: np.ndarray | None = None,
        candidate_mask_source: str | None = None,
        segmentation_status: str = "success",
    ) -> SeverityResult:
        """Compute severity metrics from lung and candidate affected-region masks."""


def score_region_extent(coverage_pct: float) -> int:
    """Map regional attention coverage percentage to 0-4 RALE-inspired extent points."""
    if coverage_pct <= 0.0:
        return 0
    if coverage_pct < 25.0:
        return 1
    if coverage_pct < 50.0:
        return 2
    if coverage_pct <= 75.0:
        return 3
    return 4


def categorize_attention_extent(overall_coverage_pct: float) -> str:
    """Map overall lung attention coverage percentage to experimental descriptive bands."""
    if overall_coverage_pct <= 0.0:
        return "No positive attention coverage"
    if overall_coverage_pct < 25.0:
        return "Low"
    if overall_coverage_pct < 50.0:
        return "Moderate"
    return "High"


def compute_rale_inspired_attribution_extent(
    *,
    left_mask: np.ndarray | None,
    right_mask: np.ndarray | None,
    raw_attribution_map: np.ndarray | None,
    transform: SpatialTransform | None,
    model_id: str,
    explained_target_class: str,
    segmentation_status: str = "success",
    threshold: float = 0.5,
    model_disagreement_present: bool = False,
) -> RaleInspiredExtentResult:
    """Compute experimental RALE-inspired attribution extent (0-16) from pneumonia-target Grad-CAM."""
    base_limitations = [
        "Adaptation inspired by Warren et al. (2018) RALE (0-48) and RadiLens draft Section 3.2.6 / Table 4.4 (0-16); not an exact reproduction of clinical RALE.",
        "Measures post-hoc pneumonia-target Grad-CAM attention coverage inside anatomical lung masks, not confirmed radiographic opacity or clinical pneumonia severity.",
        "Descriptive bands (Low / Moderate / High) are experimental attention categories, not clinically validated severity thresholds.",
    ]
    if model_disagreement_present:
        base_limitations.append(
            f"Classifier outputs disagreed; this extent measurement reflects the selected primary model ({model_id}) rather than multi-model or clinical consensus."
        )

    if explained_target_class.strip().upper() != "PNEUMONIA":
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class=explained_target_class,
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason=(
                f"Expected PNEUMONIA-target Grad-CAM attribution, got '{explained_target_class}'; "
                "NORMAL-target maps cannot be used for pneumonia-related attention extent."
            ),
            limitations=base_limitations,
        )

    if segmentation_status != "success" or left_mask is None or right_mask is None:
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason=(
                f"Valid anatomical left/right lung masks are unavailable (segmentation_status='{segmentation_status}')."
            ),
            limitations=base_limitations,
        )

    if raw_attribution_map is None or transform is None:
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason="Primary classifier pneumonia-target Grad-CAM attribution map is unavailable.",
            limitations=base_limitations,
        )

    left_raw = np.asarray(left_mask) > 0
    right_raw = np.asarray(right_mask) > 0
    if left_raw.ndim != 2 or right_raw.ndim != 2 or left_raw.shape != right_raw.shape:
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason="Anatomical lung masks have incompatible or non-2D dimensions.",
            limitations=base_limitations,
        )

    quadrants, _left_reg, _right_reg, combined_bool, orientation_desc = partition_lung_quadrants(
        left_raw, right_raw
    )
    total_lung_pixels = int(np.sum(combined_bool))
    if total_lung_pixels == 0:
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason="Combined anatomical lung mask is empty.",
            limitations=base_limitations,
        )

    for rname, rmask in quadrants.items():
        if int(np.sum(rmask)) == 0:
            return RaleInspiredExtentResult(
                status="unavailable",
                source_classifier=model_id,
                target_class="PNEUMONIA",
                attribution_threshold=round(float(threshold), 4),
                model_disagreement_present=model_disagreement_present,
                unavailable_reason=f"Anatomical lung region '{rname}' is empty; cannot compute 4-region extent.",
                limitations=base_limitations,
            )

    arr = np.asarray(raw_attribution_map, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason="Grad-CAM attribution map is non-2D or contains non-finite values.",
            limitations=base_limitations,
        )

    aligned, observed_mask = inverse_map_to_original(arr, transform, interpolation="continuous")
    if aligned.shape != combined_bool.shape:
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason="Aligned Grad-CAM map shape does not match lung mask shape.",
            limitations=base_limitations,
        )

    aligned = np.where(observed_mask, np.nan_to_num(aligned, nan=0.0), 0.0)
    pos_aligned = np.maximum(aligned, 0.0)
    if float(np.sum(pos_aligned[combined_bool])) <= 1e-12:
        return RaleInspiredExtentResult(
            status="unavailable",
            source_classifier=model_id,
            target_class="PNEUMONIA",
            attribution_threshold=round(float(threshold), 4),
            model_disagreement_present=model_disagreement_present,
            unavailable_reason="Zero valid positive pneumonia-target attribution mass inside anatomical lung masks.",
            limitations=base_limitations,
        )

    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = max(hi - lo, 1e-8)
    norm_aligned = np.clip((pos_aligned - lo) / span, 0.0, 1.0)
    active_mask = observed_mask & (norm_aligned >= threshold)

    regional_scores: list[RegionalExtentBreakdown] = []
    total_score = 0
    for rname, rmask in quadrants.items():
        r_total = int(np.sum(rmask))
        r_highlighted = int(np.sum(rmask & active_mask))
        cov_pct = (100.0 * r_highlighted) / r_total
        pts = score_region_extent(cov_pct)
        total_score += pts
        regional_scores.append(
            RegionalExtentBreakdown(
                region_name=rname,
                highlighted_pixels=r_highlighted,
                total_pixels=r_total,
                attention_coverage_percentage=round(cov_pct, 2),
                extent_score=pts,
            )
        )

    overall_highlighted = int(np.sum(combined_bool & active_mask))
    overall_cov_pct = (100.0 * overall_highlighted) / total_lung_pixels
    level = categorize_attention_extent(overall_cov_pct)

    provenance_note = (
        f"Computed from {model_id} PNEUMONIA-target Grad-CAM at threshold {threshold:.2f} "
        f"({orientation_desc})."
    )
    if model_disagreement_present:
        provenance_note += f" Models disagreed; reflects {model_id} only."

    return RaleInspiredExtentResult(
        status="success",
        total_extent_score=total_score,
        overall_attention_coverage_percentage=round(overall_cov_pct, 2),
        attention_extent_level=level,
        regional_scores=regional_scores,
        source_classifier=model_id,
        target_class="PNEUMONIA",
        technique=XAITechnique.GRADCAM,
        attribution_threshold=round(float(threshold), 4),
        model_disagreement_present=model_disagreement_present,
        provenance_note=provenance_note,
        limitations=base_limitations,
    )


def compute_attribution_coverage_proxy(
    combined_lung_mask: np.ndarray,
    raw_attribution_map: np.ndarray,
    transform: SpatialTransform,
    model_id: str,
    technique: XAITechnique,
    target_class: str,
    threshold: float = 0.5,
) -> AttributionCoverageProxyResult:
    """Compute optional experimental fraction of lung mask covered by thresholded attribution.

    Strictly separate from affected_lung_percentage and clinical severity scoring.
    """
    lung_bool = np.asarray(combined_lung_mask) > 0
    lung_pixels = int(np.sum(lung_bool))
    if lung_pixels == 0:
        raise ValueError("Cannot compute attribution proxy on an empty lung mask.")

    arr = np.asarray(raw_attribution_map, dtype=np.float32)
    aligned, observed_mask = inverse_map_to_original(arr, transform, interpolation="continuous")

    if float(np.min(arr)) < 0.0:
        # For signed attributions, take only positive evidence toward target class normalized by symmetric max
        scale = max(float(np.max(np.abs(arr))), 1e-8)
        norm_aligned = np.clip(np.nan_to_num(aligned, nan=0.0) / scale, 0.0, 1.0)
        norm_name = "positive_contribution_over_abs_max"
    else:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        span = max(hi - lo, 1e-8)
        norm_aligned = np.clip((np.nan_to_num(aligned, nan=lo) - lo) / span, 0.0, 1.0)
        norm_name = "min_max_non_negative"

    active_inside_lung = lung_bool & observed_mask & (norm_aligned >= threshold)
    frac = float(np.sum(active_inside_lung) / lung_pixels)

    return AttributionCoverageProxyResult(
        experimental=True,
        methodology_verified=False,
        model_id=model_id,
        technique=technique,
        target_class=target_class,
        normalization=norm_name,
        threshold=round(float(threshold), 4),
        attribution_lung_coverage_fraction=round(frac, 6),
    )


def _validate_binary_2d_mask(mask: np.ndarray, role: str) -> tuple[bool, np.ndarray | None, str | None]:
    """Validate that a mask is 2D, finite, and strictly binary (bool or {0, 1})."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        return False, None, f"{role} must be a 2D array, got shape {arr.shape}."

    if arr.dtype == np.bool_:
        return True, arr, None

    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        return False, None, f"{role} has unsupported dtype '{arr.dtype}'; expected boolean or binary numeric."

    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        return False, None, f"{role} contains non-finite values."

    is_binary = bool(np.all((arr == 0) | (arr == 1)))
    if not is_binary:
        return (
            False,
            None,
            f"{role} must contain strictly binary values (bool or {{0, 1}}); probabilistic or multi-level masks are rejected.",
        )
    return True, arr > 0, None


class ExperimentalAffectedAreaAssessor:
    """Experimental geometric assessor calculating candidate-mask coverage inside lung masks."""

    name = "experimental_lung_coverage_v1"
    verified = False

    def evaluate(
        self,
        combined_lung_mask: np.ndarray | None,
        candidate_region_mask: np.ndarray | None = None,
        candidate_mask_source: str | None = None,
        segmentation_status: str = "success",
        attribution_proxy: AttributionCoverageProxyResult | None = None,
        lung_coordinate_frame: str = "original_normalized_image",
        candidate_coordinate_frame: str | None = None,
    ) -> SeverityResult:
        """Compute affected lung percentage only when segmentation succeeded and a binary candidate mask is supplied."""
        clean_source = candidate_mask_source.strip() if isinstance(candidate_mask_source, str) else None
        if clean_source == "":
            clean_source = None

        if segmentation_status != "success" or combined_lung_mask is None:
            return SeverityResult(
                status="unavailable",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=clean_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS
                + [
                    f"Valid high-quality lung segmentation mask is unavailable (segmentation_status='{segmentation_status}')."
                ],
            )

        lung_ok, lung_bool, lung_err = _validate_binary_2d_mask(combined_lung_mask, "Combined lung mask")
        if not lung_ok or lung_bool is None:
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=clean_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error=lung_err or "Combined lung mask is invalid.",
            )

        lung_pixels = int(np.sum(lung_bool))
        if lung_pixels == 0:
            return SeverityResult(
                status="unavailable",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=clean_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS
                + ["Combined lung mask contains zero foreground pixels."],
            )

        if candidate_region_mask is None:
            return SeverityResult(
                status="unavailable",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS
                + ["No caller-supplied candidate affected-region mask was provided."],
            )

        if clean_source is None:
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error="Candidate-region provenance (candidate_mask_source) must be non-empty when candidate_region_mask is supplied.",
            )

        cand_ok, cand_bool, cand_err = _validate_binary_2d_mask(candidate_region_mask, "Candidate region mask")
        if not cand_ok or cand_bool is None:
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=clean_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error=cand_err or "Candidate region mask is invalid.",
            )

        if cand_bool.shape != lung_bool.shape:
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=clean_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error=(
                    f"Candidate mask shape {cand_bool.shape} does not match lung mask shape "
                    f"{lung_bool.shape}."
                ),
            )

        if (candidate_coordinate_frame != "original_normalized_image"
                or lung_coordinate_frame != "original_normalized_image"):
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=clean_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error=(
                    f"Coordinate frame mismatch: candidate_coordinate_frame='{candidate_coordinate_frame}' "
                    f"must match the supported original_normalized_image frame; lung_coordinate_frame='{lung_coordinate_frame}'."
                ),
            )

        overlap_pixels = int(np.sum(lung_bool & cand_bool))
        affected_pct = round((overlap_pixels / lung_pixels) * 100.0, 2)

        return SeverityResult(
            status="success",
            experimental=True,
            methodology=self.name,
            methodology_verified=False,
            affected_lung_percentage=affected_pct,
            rale_inspired_score_out_of_16=None,
            severity_category="UNAVAILABLE_EXPERIMENTAL",
            candidate_mask_source=clean_source,
            attribution_proxy=attribution_proxy,
            limitations=DEFAULT_LIMITATIONS
            + [
                f"Coordinate frame check verified shape {lung_bool.shape} under declared frame '{lung_coordinate_frame}'; matching dimensions alone do not independently verify anatomical co-registration.",
                "RALE-inspired score out of 16 and severity category remain unset until clinical quadrant scoring rules are verified.",
            ],
        )
