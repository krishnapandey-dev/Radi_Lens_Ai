"""Modular input technical quality and chest X-ray suitability assessment."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.content_verifier import TorchXRayVisionViewVerifier
from backend.schemas import SuitabilityOutcome, SuitabilityResult


MAX_SUITABILITY_EDGE = 1024

DEFAULT_SUITABILITY_LIMITATIONS = [
    "Technical quality checks (intensity range, contrast, clipping, RGB channel spread) cannot prove an image is a real frontal chest radiograph.",
    "The integrated TorchXRayVision xinario ResNet-50 view classifier only separates Frontal vs. Lateral chest views; it cannot alone prove chest-radiograph identity over non-chest X-rays or arbitrary grayscale photographs.",
    "Softmax outputs from the pretrained view classifier are uncalibrated scores, not calibrated probabilities; automatic suitability acceptance is disabled; human review is required for controlled research inference.",
    "Inputs exceeding 1024 px on their longest edge are downsampled before quality and view verification; downsampled checks are approximate and do not establish radiograph identity.",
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
        if content_verifier is not None:
            self.content_verifier = content_verifier
        elif self.config.enable_pretrained_content_verifier:
            self.content_verifier = TorchXRayVisionViewVerifier(config=self.config)
        else:
            self.content_verifier = ConservativeUnverifiedChecker()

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
    def _compute_metrics_from_image(cls, work_img: Image.Image) -> dict[str, float]:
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

        return {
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
        metrics = cls._compute_metrics_from_image(work_img)
        return metrics, orig_dims, assess_dims, downsampled

    def assess(
        self,
        image: Image.Image,
        config: EngineConfig | None = None,
    ) -> SuitabilityResult:
        """Evaluate technical quality and radiographic suitability without allowing request bypass."""
        cfg = config or self.config
        work_img, orig_dims, assess_dims, downsampled = self._prepare_assessment_image(image)
        metrics = self._compute_metrics_from_image(work_img)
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
                verifier_model_version=getattr(self.content_verifier, "model_version", None),
                verifier_weight_source=getattr(self.content_verifier, "weight_source", None),
                verifier_license=getattr(self.content_verifier, "license_name", None),
                original_dimensions=orig_dims,
                assessment_dimensions=assess_dims,
                downsampled_for_assessment=downsampled,
                reasons=rejection_reasons,
                technical_metrics=metrics,
                radiographic_verification_status="REJECTED_BY_TECHNICAL_QUALITY_CHECK",
                limitations=DEFAULT_SUITABILITY_LIMITATIONS,
            )

        verifier_model_version = getattr(self.content_verifier, "model_version", None)
        verifier_weight_source = getattr(self.content_verifier, "weight_source", None)
        verifier_license = getattr(self.content_verifier, "license_name", None)
        verifier_scores = None

        use_detailed = (
            isinstance(self.content_verifier, TorchXRayVisionViewVerifier)
            and "verify" not in self.content_verifier.__dict__
        )
        if use_detailed:
            assert isinstance(self.content_verifier, TorchXRayVisionViewVerifier)
            det = self.content_verifier.verify_detailed(work_img, config=cfg)
            outcome = det.outcome
            verifier_reasons = list(det.reasons)
            ver_status = det.verification_status
            verifier_model_version = det.model_version
            verifier_weight_source = det.weight_source
            verifier_license = det.license_name
            verifier_scores = det.scores
        else:
            outcome, verifier_reasons, ver_status = self.content_verifier.verify(work_img)
            verifier_reasons = list(verifier_reasons)

        if ver_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED":
            permitted = False
            verifier_reasons.append("Verifier infrastructure failure blocks inference, including research mode.")
        elif outcome == SuitabilityOutcome.ACCEPTED:
            permitted = True
        elif outcome == SuitabilityOutcome.UNCERTAIN:
            permitted = bool(cfg.allow_uncertain_inputs)
            if not permitted:
                verifier_reasons.append(
                    "Server policy blocks UNCERTAIN inputs from ordinary diagnostic execution (allow_uncertain_inputs=False)."
                )
            else:
                verifier_reasons.append(
                    "Eligible for trusted research review only; pipeline requires separate per-image human confirmation."
                )
        else:
            permitted = False

        return SuitabilityResult(
            outcome=outcome,
            permitted_to_proceed=permitted,
            assessment_method=self.content_verifier.method_name,
            verifier_model_version=verifier_model_version,
            verifier_weight_source=verifier_weight_source,
            verifier_license=verifier_license,
            verifier_scores=verifier_scores,
            original_dimensions=orig_dims,
            assessment_dimensions=assess_dims,
            downsampled_for_assessment=downsampled,
            reasons=verifier_reasons,
            technical_metrics=metrics,
            radiographic_verification_status=ver_status,
            limitations=DEFAULT_SUITABILITY_LIMITATIONS,
        )
