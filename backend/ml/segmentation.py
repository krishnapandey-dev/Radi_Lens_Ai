"""TorchXRayVision ChestX-Det PSPNet lung segmentation with quality validation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.preprocessing import apply_lung_mask_to_image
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
        """Pad image to square (preserving aspect ratio) and scale to [-1024, 1024] at 512x512.

        Returns (tensor_1x1x512x512, (square_side, pad_top, pad_left, orig_h, orig_w)).
        """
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

        # xrv.datasets.normalize scales [0, 255] -> [-1024, 1024] and prepends channel dim.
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
        # Left lung: cyan-blue, Right lung: emerald-green
        overlay[left_mask > 0] = 0.65 * base[left_mask > 0] + 0.35 * np.array([30.0, 180.0, 240.0])
        overlay[right_mask > 0] = 0.65 * base[right_mask > 0] + 0.35 * np.array([40.0, 210.0, 140.0])
        return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")

    @staticmethod
    def _validate_masks(
        left_mask: np.ndarray,
        right_mask: np.ndarray,
        combined_mask: np.ndarray,
        expected_shape: tuple[int, int],
    ) -> MaskQualityIndicators:
        dims_ok = (
            left_mask.shape == expected_shape
            and right_mask.shape == expected_shape
            and combined_mask.shape == expected_shape
        )
        finite_ok = bool(
            np.isfinite(left_mask).all()
            and np.isfinite(right_mask).all()
            and np.isfinite(combined_mask).all()
        )
        left_cov = float(np.mean(left_mask > 0))
        right_cov = float(np.mean(right_mask > 0))
        comb_cov = float(np.mean(combined_mask > 0))

        warnings: list[str] = []
        plausible = True
        if comb_cov < 0.05:
            plausible = False
            warnings.append(
                f"Combined lung coverage ({comb_cov:.3f}) is below 5%; image may not be a standard chest radiograph or segmentation failed."
            )
        elif comb_cov > 0.85:
            plausible = False
            warnings.append(
                f"Combined lung coverage ({comb_cov:.3f}) exceeds 85%; mask may be over-segmented."
            )
        if left_cov == 0.0 or right_cov == 0.0:
            warnings.append("One lung mask channel has zero coverage.")

        return MaskQualityIndicators(
            dimensions_valid=dims_ok,
            values_finite=finite_ok,
            left_lung_coverage=round(left_cov, 6),
            right_lung_coverage=round(right_cov, 6),
            combined_lung_coverage=round(comb_cov, 6),
            plausible_coverage=plausible,
            warnings=warnings,
        )

    def segment(
        self,
        image: Image.Image,
        save_artifacts: bool = True,
        artifact_prefix: str = "seg",
    ) -> SegmentationBundle:
        """Run PSPNet lung segmentation, preserving original image aspect ratio and geometry."""
        t0 = time.perf_counter()
        orig_w, orig_h = image.size
        threshold = float(self.config.segmentation_threshold)

        try:
            model = self._get_model()
            left_idx = model.targets.index(self.LEFT_LUNG_TARGET)
            right_idx = model.targets.index(self.RIGHT_LUNG_TARGET)

            x, (side, pad_top, pad_left, _h, _w) = self._prepare_xrv_tensor(image)
            with torch.inference_mode():
                logits = model(x)
                if not torch.isfinite(logits).all():
                    raise ValueError("Segmentation model produced non-finite logits.")
                probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

            left_prob_512 = probs[left_idx]
            right_prob_512 = probs[right_idx]

            # Un-pad square probability maps back to exact original (H, W) preserving aspect ratio
            left_square = cv2.resize(left_prob_512, (side, side), interpolation=cv2.INTER_LINEAR)
            right_square = cv2.resize(right_prob_512, (side, side), interpolation=cv2.INTER_LINEAR)
            left_prob = left_square[pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]
            right_prob = right_square[pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]

            left_mask = (left_prob >= threshold).astype(np.uint8)
            right_mask = (right_prob >= threshold).astype(np.uint8)
            combined_mask = np.logical_or(left_mask > 0, right_mask > 0).astype(np.uint8)

            quality = self._validate_masks(
                left_mask,
                right_mask,
                combined_mask,
                expected_shape=(orig_h, orig_w),
            )
            if not (quality.dimensions_valid and quality.values_finite):
                raise ValueError("Generated masks failed dimension or finiteness validation.")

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

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result = SegmentationResult(
                status="success",
                original_size=(orig_w, orig_h),
                threshold=threshold,
                latency_ms=latency_ms,
                quality=quality,
                **paths,
            )
            return SegmentationBundle(
                result=result,
                left_mask=left_mask,
                right_mask=right_mask,
                combined_mask=combined_mask,
                lung_focused_image=lung_focused,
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
                    error=str(exc),
                )
            )
