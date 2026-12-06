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
    ) -> SeverityResult:
        """Compute affected lung percentage only when segmentation succeeded and a candidate mask is supplied."""
        if segmentation_status != "success" or combined_lung_mask is None:
            return SeverityResult(
                status="unavailable",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS
                + [
                    f"Valid high-quality lung segmentation mask is unavailable (segmentation_status='{segmentation_status}')."
                ],
            )

        lung = np.asarray(combined_lung_mask)
        if lung.ndim != 2 or not np.isfinite(lung).all():
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error="Combined lung mask must be a finite 2D array.",
            )

        lung_bool = lung > 0
        lung_pixels = int(np.sum(lung_bool))
        if lung_pixels == 0:
            return SeverityResult(
                status="unavailable",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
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

        cand = np.asarray(candidate_region_mask)
        if cand.shape != lung_bool.shape or not np.isfinite(cand).all():
            return SeverityResult(
                status="failed",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                candidate_mask_source=candidate_mask_source,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
                attribution_proxy=attribution_proxy,
                limitations=DEFAULT_LIMITATIONS,
                error=(
                    f"Candidate mask shape {cand.shape} does not match lung mask shape "
                    f"{lung_bool.shape}, or contains non-finite values."
                ),
            )

        overlap_pixels = int(np.sum(lung_bool & (cand > 0)))
        affected_pct = round((overlap_pixels / lung_pixels) * 100.0, 2)

        return SeverityResult(
            status="success",
            experimental=True,
            methodology=self.name,
            methodology_verified=False,
            affected_lung_percentage=affected_pct,
            rale_inspired_score_out_of_16=None,
            severity_category="UNAVAILABLE_EXPERIMENTAL",
            candidate_mask_source=candidate_mask_source or "caller_supplied_mask",
            attribution_proxy=attribution_proxy,
            limitations=DEFAULT_LIMITATIONS
            + [
                "RALE-inspired score out of 16 and severity category remain unset until clinical quadrant scoring rules are verified."
            ],
        )
