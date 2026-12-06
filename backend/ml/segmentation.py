"""TorchXRayVision ChestX-Det PSPNet lung segmentation with strict quality gating."""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import RLock

import cv2
import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.preprocessing import apply_lung_mask_to_image
from backend.ml.security import sanitize_error_message
from backend.schemas import MaskQualityIndicators, SegmentationResult


@dataclass
class SegmentationBundle:
    """In-memory segmentation masks paired with serializable metadata."""

    result: SegmentationResult
    left_mask: np.ndarray | None = None
    right_mask: np.ndarray | None = None
    combined_mask: np.ndarray | None = None
    lung_focused_image: Image.Image | None = None
    overlay_image: Image.Image | None = None


def evaluate_mask_quality(
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    combined_mask: np.ndarray,
    expected_shape: tuple[int, int],
    cfg: EngineConfig,
    probs_finite: bool = True,
) -> MaskQualityIndicators:
    """Validate mask geometry, finiteness, binary integrity, coverage, and lung overlap."""
    dims_ok = (
        left_mask.shape == expected_shape
        and right_mask.shape == expected_shape
        and combined_mask.shape == expected_shape
    )
    finite_ok = bool(
        probs_finite
        and np.isfinite(left_mask).all()
        and np.isfinite(right_mask).all()
        and np.isfinite(combined_mask).all()
    )
    binary_ok = bool(
        np.isin(left_mask, [0, 1]).all()
        and np.isin(right_mask, [0, 1]).all()
        and np.isin(combined_mask, [0, 1]).all()
    )

    left_bool = left_mask > 0
    right_bool = right_mask > 0
    comb_bool = combined_mask > 0

    left_cov = float(np.mean(left_bool)) if dims_ok else 0.0
    right_cov = float(np.mean(right_bool)) if dims_ok else 0.0
    comb_cov = float(np.mean(comb_bool)) if dims_ok else 0.0
    non_empty = comb_cov > 0.0

    union_pixels = int(np.sum(left_bool | right_bool)) if dims_ok else 0
    overlap_pixels = int(np.sum(left_bool & right_bool)) if dims_ok else 0
    overlap_ratio = (overlap_pixels / union_pixels) if union_pixels > 0 else 0.0

    left_present = left_cov >= cfg.min_single_lung_coverage
    right_present = right_cov >= cfg.min_single_lung_coverage
    plausible_cov = cfg.min_combined_lung_coverage <= comb_cov <= cfg.max_combined_lung_coverage

    plausible_geom = True
    warnings: list[str] = []

    if not dims_ok:
        plausible_geom = False
        warnings.append("Mask dimensions do not match original image dimensions.")
    if not finite_ok:
        plausible_geom = False
        warnings.append("Segmentation probabilities or masks contain non-finite values.")
    if not binary_ok:
        plausible_geom = False
        warnings.append("Segmentation masks contain non-binary values.")
    if not non_empty:
        plausible_geom = False
        warnings.append("Combined lung mask is empty (0% coverage).")
    else:
        if not left_present:
            warnings.append(
                f"Left lung coverage ({left_cov:.3f}) is below provisional minimum ({cfg.min_single_lung_coverage:.3f})."
            )
        if not right_present:
            warnings.append(
                f"Right lung coverage ({right_cov:.3f}) is below provisional minimum ({cfg.min_single_lung_coverage:.3f})."
            )
        if comb_cov < cfg.min_combined_lung_coverage:
            warnings.append(
                f"Combined lung coverage ({comb_cov:.3f}) is below provisional minimum ({cfg.min_combined_lung_coverage:.3f})."
            )
        elif comb_cov > cfg.max_combined_lung_coverage:
            warnings.append(
                f"Combined lung coverage ({comb_cov:.3f}) exceeds provisional maximum ({cfg.max_combined_lung_coverage:.3f})."
            )
        if overlap_ratio > cfg.max_lung_overlap_ratio:
            plausible_geom = False
            warnings.append(
                f"Left/right lung mask overlap ({overlap_ratio:.3f}) exceeds provisional maximum ({cfg.max_lung_overlap_ratio:.3f})."
            )

        # Basic spatial span sanity check when both lungs are present
        if dims_ok and left_present and right_present:
            ys_l, xs_l = np.where(left_bool)
            ys_r, xs_r = np.where(right_bool)
            span_ok = (
                (ys_l.max() - ys_l.min() + 1) >= max(4, int(0.05 * expected_shape[0]))
                and (ys_r.max() - ys_r.min() + 1) >= max(4, int(0.05 * expected_shape[0]))
                and (xs_l.max() - xs_l.min() + 1) >= max(4, int(0.05 * expected_shape[1]))
                and (xs_r.max() - xs_r.min() + 1) >= max(4, int(0.05 * expected_shape[1]))
            )
            if not span_ok:
                plausible_geom = False
                warnings.append("Lung mask spatial bounding span is implausibly small.")

    return MaskQualityIndicators(
        dimensions_valid=dims_ok,
        values_finite=finite_ok,
        binary_valid=binary_ok,
        non_empty=non_empty,
        left_lung_present=left_present,
        right_lung_present=right_present,
        left_lung_coverage=round(left_cov, 6),
        right_lung_coverage=round(right_cov, 6),
        combined_lung_coverage=round(comb_cov, 6),
        lung_overlap_ratio=round(overlap_ratio, 6),
        plausible_coverage=plausible_cov,
        plausible_geometry=plausible_geom,
        warnings=warnings,
    )


class LungSegmenter:
    """Wrapper around TorchXRayVision's pretrained ChestX-Det PSPNet segmentation model."""

    LEFT_LUNG_TARGET = "Left Lung"
    RIGHT_LUNG_TARGET = "Right Lung"

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or get_default_config()
        self._model: xrv.baseline_models.chestx_det.PSPNet | None = None
        self._lock = RLock()

    def _get_model(self) -> xrv.baseline_models.chestx_det.PSPNet:
        with self._lock:
            if self._model is None:
                model = xrv.baseline_models.chestx_det.PSPNet()
                model.eval()
                self._model = model
            return self._model

    @staticmethod
    def _prepare_xrv_tensor(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int, int, int, int]]:
        """Pad image to square (preserving aspect ratio) and scale to [-1024, 1024] at 512x512."""
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        orig_h, orig_w = gray.shape
        side = max(orig_h, orig_w)
        pad_top = (side - orig_h) // 2
        pad_bottom = side - orig_h - pad_top
        pad_left = (side - orig_w) // 2
        pad_right = side - orig_w - pad_left

        if pad_top or pad_bottom or pad_left or pad_right:
            square = np.pad(
                gray,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=0.0,
            )
        else:
            square = gray

        if side != 512:
            interp = cv2.INTER_AREA if side > 512 else cv2.INTER_LINEAR
            square_512 = cv2.resize(square, (512, 512), interpolation=interp)
        else:
            square_512 = square

        normalized = xrv.datasets.normalize(square_512, maxval=255.0, reshape=True)
        tensor = torch.from_numpy(normalized).unsqueeze(0).float()
        return tensor, (side, pad_top, pad_left, orig_h, orig_w)

    @staticmethod
    def _build_overlay(
        image: Image.Image,
        left_mask: np.ndarray,
        right_mask: np.ndarray,
    ) -> Image.Image:
        """Render semi-transparent anatomical left/right lung mask overlay at original size."""
        base = np.asarray(image.convert("RGB"), dtype=np.float32)
        overlay = base.copy()
        overlay[left_mask > 0] = 0.65 * base[left_mask > 0] + 0.35 * np.array([30.0, 180.0, 240.0])
        overlay[right_mask > 0] = 0.65 * base[right_mask > 0] + 0.35 * np.array([40.0, 210.0, 140.0])
        return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")

    def segment(
        self,
        image: Image.Image,
        save_artifacts: bool = True,
        artifact_prefix: str = "seg",
    ) -> SegmentationBundle:
        """Run PSPNet lung segmentation with explicit quality gating (`success` vs `degraded` vs `failed`)."""
        t0 = time.perf_counter()
        orig_w, orig_h = image.size
        threshold = float(self.config.segmentation_threshold)

        try:
            model = self._get_model()
            left_idx = model.targets.index(self.LEFT_LUNG_TARGET)
            right_idx = model.targets.index(self.RIGHT_LUNG_TARGET)

            x, (side, pad_top, pad_left, _h, _w) = self._prepare_xrv_tensor(image)
            with self._lock:
                with torch.inference_mode():
                    logits = model(x)
                    if not torch.isfinite(logits).all():
                        raise ValueError("Segmentation model produced non-finite logits.")
                    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

            left_prob_512 = probs[left_idx]
            right_prob_512 = probs[right_idx]
            probs_finite = bool(np.isfinite(left_prob_512).all() and np.isfinite(right_prob_512).all())

            left_square = cv2.resize(left_prob_512, (side, side), interpolation=cv2.INTER_LINEAR)
            right_square = cv2.resize(right_prob_512, (side, side), interpolation=cv2.INTER_LINEAR)
            left_prob = left_square[pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]
            right_prob = right_square[pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]

            left_mask = (left_prob >= threshold).astype(np.uint8)
            right_mask = (right_prob >= threshold).astype(np.uint8)
            combined_mask = np.logical_or(left_mask > 0, right_mask > 0).astype(np.uint8)

            quality = evaluate_mask_quality(
                left_mask=left_mask,
                right_mask=right_mask,
                combined_mask=combined_mask,
                expected_shape=(orig_h, orig_w),
                cfg=self.config,
                probs_finite=probs_finite,
            )

            if not (quality.dimensions_valid and quality.values_finite and quality.binary_valid):
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return SegmentationBundle(
                    result=SegmentationResult(
                        status="failed",
                        original_size=(orig_w, orig_h),
                        threshold=threshold,
                        latency_ms=latency_ms,
                        quality=quality,
                        error="Generated masks failed integrity checks (dimensions/finiteness/binary).",
                    )
                )

            is_high_quality = (
                quality.non_empty
                and quality.left_lung_present
                and quality.right_lung_present
                and quality.plausible_coverage
                and quality.plausible_geometry
            )
            seg_status = "success" if is_high_quality else "degraded"

            lung_focused = apply_lung_mask_to_image(image, combined_mask)
            overlay = self._build_overlay(image, left_mask, right_mask)

            paths: dict[str, str | None] = {
                "combined_mask_path": None,
                "left_mask_path": None,
                "right_mask_path": None,
                "lung_focused_image_path": None,
                "overlay_path": None,
            }
            if save_artifacts:
                try:
                    out_dir = self.config.outputs_dir / "segmentation"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    p_comb = out_dir / f"{artifact_prefix}_combined_mask.png"
                    p_left = out_dir / f"{artifact_prefix}_left_mask.png"
                    p_right = out_dir / f"{artifact_prefix}_right_mask.png"
                    p_focus = out_dir / f"{artifact_prefix}_lung_focused.png"
                    p_over = out_dir / f"{artifact_prefix}_overlay.png"

                    Image.fromarray(combined_mask * 255, mode="L").save(p_comb)
                    Image.fromarray(left_mask * 255, mode="L").save(p_left)
                    Image.fromarray(right_mask * 255, mode="L").save(p_right)
                    lung_focused.save(p_focus)
                    overlay.save(p_over)

                    paths = {
                        "combined_mask_path": str(p_comb),
                        "left_mask_path": str(p_left),
                        "right_mask_path": str(p_right),
                        "lung_focused_image_path": str(p_focus),
                        "overlay_path": str(p_over),
                    }
                except OSError as exc:
                    quality.warnings.append(
                        f"Artifact persistence skipped: {sanitize_error_message(exc, 'seg_artifact_save')}"
                    )

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result = SegmentationResult(
                status=seg_status,  # type: ignore[arg-type]
                original_size=(orig_w, orig_h),
                threshold=threshold,
                latency_ms=latency_ms,
                quality=quality,
                error=(
                    "; ".join(quality.warnings) if seg_status == "degraded" and quality.warnings else None
                ),
                **paths,
            )
            return SegmentationBundle(
                result=result,
                left_mask=left_mask if seg_status == "success" else None,
                right_mask=right_mask if seg_status == "success" else None,
                combined_mask=combined_mask if seg_status == "success" else None,
                lung_focused_image=lung_focused if seg_status == "success" else None,
                overlay_image=overlay,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SegmentationBundle(
                result=SegmentationResult(
                    status="failed",
                    original_size=(orig_w, orig_h),
                    threshold=threshold,
                    latency_ms=latency_ms,
                    error=sanitize_error_message(exc, "lung_segmentation"),
                )
            )
