"""Modular input technical quality and chest X-ray suitability assessment."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.schemas import SuitabilityOutcome, SuitabilityResult


MAX_SUITABILITY_EDGE = 1024

DEFAULT_SUITABILITY_LIMITATIONS = [
    "Technical quality checks (intensity range, contrast, clipping, RGB channel spread) cannot prove an image is a real frontal chest radiograph.",
    "No verified chest-vs-non-chest radiographic discriminator is enabled in Phase 1.1; grayscale images passing quality checks return UNCERTAIN unless a verified verifier is plugged in.",
    "Inputs exceeding 1024 px on their longest edge are downsampled before quality analysis; downsampled quality checks are approximate and do not establish radiograph identity.",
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
    def _prepare_assessment_image(
        image: Image.Image,
        max_edge: int = MAX_SUITABILITY_EDGE,
    ) -> tuple[Image.Image, tuple[int, int], tuple[int, int], bool]:
        """Return a bounded-resolution assessment copy without modifying or upscaling the original."""
        orig_w, orig_h = image.size
        longest = max(orig_w, orig_h)
        if longest <= max_edge:
            return image, (orig_w, orig_h), (orig_w, orig_h), False

        if orig_w >= orig_h:
            new_w = max_edge
            new_h = max(1, int(round(orig_h * (max_edge / float(orig_w)))))
        else:
            new_h = max_edge
            new_w = max(1, int(round(orig_w * (max_edge / float(orig_h)))))

        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return resized, (orig_w, orig_h), (new_w, new_h), True

    @classmethod
    def _compute_metrics(
        cls,
        image: Image.Image,
        max_edge: int = MAX_SUITABILITY_EDGE,
    ) -> tuple[dict[str, float], tuple[int, int], tuple[int, int], bool]:
        work_img, orig_dims, assess_dims, downsampled = cls._prepare_assessment_image(
            image,
            max_edge=max_edge,
        )
        # Convert the bounded-resolution image to uint8 arrays; never allocate full-res float32 arrays.
        rgb_u8 = np.asarray(work_img if work_img.mode == "RGB" else work_img.convert("RGB"), dtype=np.uint8)
        max_c = np.max(rgb_u8, axis=2)
        min_c = np.min(rgb_u8, axis=2)
        # max_c >= min_c pointwise, so uint8 subtraction stays strictly in [0, 255] with no underflow.
        channel_spread = max_c - min_c
        mean_rgb_spread = float(np.mean(channel_spread, dtype=np.float64))
        high_chroma_fraction = float(np.mean(channel_spread > 30, dtype=np.float64))
        del rgb_u8, max_c, min_c, channel_spread

        gray_u8 = np.asarray(work_img if work_img.mode == "L" else work_img.convert("L"), dtype=np.uint8)
        p1, p5, p95, p99 = np.percentile(gray_u8, [1.0, 5.0, 95.0, 99.0])
        gray_mean = float(np.mean(gray_u8, dtype=np.float64))
        gray_std = float(np.std(gray_u8, dtype=np.float64))
        clipped_fraction = float(np.mean((gray_u8 <= 2) | (gray_u8 >= 253), dtype=np.float64))
        del gray_u8

        metrics = {
            "gray_mean": round(gray_mean, 4),
            "gray_std": round(gray_std, 4),
            "gray_p01": round(float(p1), 4),
            "gray_p05": round(float(p5), 4),
            "gray_p95": round(float(p95), 4),
            "gray_p99": round(float(p99), 4),
            "dynamic_range_p99_p01": round(float(p99) - float(p1), 4),
            "mean_rgb_channel_spread": round(mean_rgb_spread, 4),
            "high_chroma_pixel_fraction": round(high_chroma_fraction, 4),
            "clipped_extreme_fraction": round(clipped_fraction, 4),
        }
        return metrics, orig_dims, assess_dims, downsampled

    def assess(
        self,
        image: Image.Image,
        config: EngineConfig | None = None,
    ) -> SuitabilityResult:
        """Evaluate technical quality and radiographic suitability without allowing request bypass."""
        cfg = config or self.config
        metrics, orig_dims, assess_dims, downsampled = self._compute_metrics(image)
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
                original_dimensions=orig_dims,
                assessment_dimensions=assess_dims,
                downsampled_for_assessment=downsampled,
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
            original_dimensions=orig_dims,
            assessment_dimensions=assess_dims,
            downsampled_for_assessment=downsampled,
            reasons=verifier_reasons,
            technical_metrics=metrics,
            radiographic_verification_status=ver_status,
            limitations=DEFAULT_SUITABILITY_LIMITATIONS,
        )
