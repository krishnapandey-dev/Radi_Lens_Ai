"""Experimental affected-lung area, attribution proxy, and pluggable RALE-inspired severity interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from backend.ml.geometry import inverse_map_to_original
from backend.schemas import (
    AttributionCoverageProxyResult,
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

        if candidate_coordinate_frame is not None:
            cand_frame = candidate_coordinate_frame.strip()
            lung_frame = lung_coordinate_frame.strip()
            if not cand_frame or cand_frame != lung_frame:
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
                        f"does not match lung_coordinate_frame='{lung_coordinate_frame}'."
                    ),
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
