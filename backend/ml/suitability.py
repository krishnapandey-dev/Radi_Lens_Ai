"""Modular input technical quality and chest X-ray suitability assessment."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.schemas import SuitabilityOutcome, SuitabilityResult


DEFAULT_SUITABILITY_LIMITATIONS = [
    "Technical quality checks (intensity range, contrast, clipping, RGB channel spread) cannot prove an image is a real frontal chest radiograph.",
    "No verified chest-vs-non-chest radiographic discriminator is enabled in Phase 1.1; grayscale images passing quality checks return UNCERTAIN unless a verified verifier is plugged in.",
    "Synthetic or research-override outputs must never be presented as clinically validated diagnoses.",
]


class RadiographContentVerifier(Protocol):
    """Optional pluggable verifier for future validated chest X-ray identification."""

    method_name: str

    def verify(self, image: Image.Image) -> tuple[SuitabilityOutcome, list[str], str]:
        """Return (outcome, reasons, verification_status) for a quality-passing grayscale image."""


class ConservativeUnverifiedChecker:
    """Default conservative handler when no validated radiographic discriminator is installed."""

    method_name = "technical_quality_plus_conservative_uncertain_v1"

    def verify(self, image: Image.Image) -> tuple[SuitabilityOutcome, list[str], str]:
        return (
            SuitabilityOutcome.UNCERTAIN,
            [
                "Image passed technical quality checks, but chest radiograph identity cannot be reliably verified without a validated anatomical/DICOM check."
            ],
            "UNVERIFIED_TECHNICAL_HEURISTICS_ONLY",
        )


class ChestXRaySuitabilityAssessor:
    """Assess technical quality and enforce suitability gating before diagnostic inference."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        content_verifier: RadiographContentVerifier | None = None,
    ) -> None:
        self.config = config or get_default_config()
        self.content_verifier = content_verifier or ConservativeUnverifiedChecker()

    @staticmethod
    def _compute_metrics(image: Image.Image) -> dict[str, float]:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        gray = np.asarray(image.convert("L"), dtype=np.float32)

        channel_spread = np.max(rgb, axis=2) - np.min(rgb, axis=2)
        p1, p5, p95, p99 = np.percentile(gray, [1.0, 5.0, 95.0, 99.0])

        return {
            "gray_mean": round(float(np.mean(gray)), 4),
            "gray_std": round(float(np.std(gray)), 4),
            "gray_p01": round(float(p1), 4),
            "gray_p05": round(float(p5), 4),
            "gray_p95": round(float(p95), 4),
            "gray_p99": round(float(p99), 4),
            "dynamic_range_p99_p01": round(float(p99 - p1), 4),
            "mean_rgb_channel_spread": round(float(np.mean(channel_spread)), 4),
            "high_chroma_pixel_fraction": round(float(np.mean(channel_spread > 30.0)), 4),
            "clipped_extreme_fraction": round(float(np.mean((gray <= 2.0) | (gray >= 253.0))), 4),
        }

    def assess(
        self,
        image: Image.Image,
        config: EngineConfig | None = None,
    ) -> SuitabilityResult:
        """Evaluate technical quality and radiographic suitability without allowing request bypass."""
        cfg = config or self.config
        metrics = self._compute_metrics(image)
        rejection_reasons: list[str] = []

        if metrics["gray_std"] < 3.0 or metrics["dynamic_range_p99_p01"] < 10.0:
            rejection_reasons.append("BLANK_OR_CONSTANT_IMAGE: Image exhibits negligible intensity variation.")
        if metrics["gray_mean"] < 12.0 or metrics["gray_p95"] < 25.0:
            rejection_reasons.append("EXTREME_UNDEREXPOSURE: Image intensity is severely underexposed.")
        if metrics["gray_mean"] > 243.0 or metrics["gray_p05"] > 230.0:
            rejection_reasons.append("EXTREME_OVEREXPOSURE: Image intensity is severely overexposed.")
        if (
            metrics["dynamic_range_p99_p01"] < 20.0
            or metrics["gray_std"] < 8.0
            or (metrics["clipped_extreme_fraction"] > 0.90 and metrics["gray_std"] < 20.0)
        ) and not any("BLANK_OR_CONSTANT_IMAGE" in r for r in rejection_reasons):
            rejection_reasons.append("LOW_CONTRAST_OR_DEGRADED: Image contrast is severely degraded or clipped.")
        if metrics["mean_rgb_channel_spread"] > 18.0 or metrics["high_chroma_pixel_fraction"] > 0.15:
            rejection_reasons.append(
                "NON_RADIOGRAPH_COLOR_IMAGE: Strong chromatic color content indicates a non-radiograph image."
            )

        if rejection_reasons:
            return SuitabilityResult(
                outcome=SuitabilityOutcome.REJECTED,
                permitted_to_proceed=False,
                assessment_method=self.content_verifier.method_name,
                reasons=rejection_reasons,
                technical_metrics=metrics,
                radiographic_verification_status="REJECTED_BY_TECHNICAL_QUALITY_CHECK",
                limitations=DEFAULT_SUITABILITY_LIMITATIONS,
            )

        outcome, verifier_reasons, ver_status = self.content_verifier.verify(image)
        if outcome == SuitabilityOutcome.ACCEPTED:
            permitted = True
        elif outcome == SuitabilityOutcome.UNCERTAIN:
            permitted = bool(cfg.allow_uncertain_inputs)
            if not permitted:
                verifier_reasons = list(verifier_reasons) + [
                    "Server policy blocks UNCERTAIN inputs from ordinary diagnostic execution (allow_uncertain_inputs=False)."
                ]
            else:
                verifier_reasons = list(verifier_reasons) + [
                    "Permitted only via server-side research configuration (allow_uncertain_inputs=True); output is unvalidated."
                ]
        else:
            permitted = False

        return SuitabilityResult(
            outcome=outcome,
            permitted_to_proceed=permitted,
            assessment_method=self.content_verifier.method_name,
            reasons=verifier_reasons,
            technical_metrics=metrics,
            radiographic_verification_status=ver_status,
            limitations=DEFAULT_SUITABILITY_LIMITATIONS,
        )
