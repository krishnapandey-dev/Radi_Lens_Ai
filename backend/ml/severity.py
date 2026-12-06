"""Experimental affected-lung area and pluggable RALE-inspired severity interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from backend.schemas import SeverityResult


DEFAULT_LIMITATIONS = [
    "Original training-time RALE quadrant/opacity methodology is not present in the workspace.",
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
    ) -> SeverityResult:
        """Compute affected lung percentage only when segmentation succeeded and a candidate mask is supplied."""
        if segmentation_status != "success" or combined_lung_mask is None:
            return SeverityResult(
                status="unavailable",
                experimental=True,
                methodology=self.name,
                methodology_verified=False,
                severity_category="UNAVAILABLE_EXPERIMENTAL",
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
            limitations=DEFAULT_LIMITATIONS
            + [
                "RALE-inspired score out of 16 and severity category remain unset until clinical quadrant scoring rules are verified."
            ],
        )
