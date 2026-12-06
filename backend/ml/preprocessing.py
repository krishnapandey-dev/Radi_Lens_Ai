"""Configurable classifier preprocessing with spatial transform tracking."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF

from backend.ml.geometry import compute_spatial_transform
from backend.schemas import PreprocessingSpec, SpatialTransform


def validate_preprocessing_spec(
    spec: PreprocessingSpec,
    expected_input_size: tuple[int, int] | None = None,
) -> None:
    """Validate finite normalization bounds, positive std, and supported geometry dimensions."""
    h, w = spec.input_size
    if h <= 0 or w <= 0:
        raise ValueError(f"input_size must contain positive integers, got {spec.input_size}.")
    if expected_input_size is not None and spec.input_size != expected_input_size:
        raise ValueError(
            f"Unsupported preprocessing input_size {spec.input_size}; expected {expected_input_size}."
        )
    if spec.resize_strategy not in ("direct_bilinear", "resize_256_center_crop_224"):
        raise ValueError(f"Unsupported resize_strategy: {spec.resize_strategy}")
    if spec.resize_strategy == "resize_256_center_crop_224" and (h > 256 or w > 256):
        raise ValueError(
            f"input_size {spec.input_size} cannot exceed 256 for resize_256_center_crop_224."
        )
    if not all(math.isfinite(m) for m in spec.normalize_mean):
        raise ValueError(f"normalize_mean values must be finite, got {spec.normalize_mean}.")
    if not all(math.isfinite(s) and s > 0.0 for s in spec.normalize_std):
        raise ValueError(f"normalize_std values must be finite and > 0, got {spec.normalize_std}.")


def prepare_classifier_inputs(
    image: Image.Image,
    spec: PreprocessingSpec,
    encoded_width: int | None = None,
    encoded_height: int | None = None,
    exif_transposed: bool = False,
) -> tuple[torch.Tensor, np.ndarray, SpatialTransform]:
    """Return ((1, 3, H, W) tensor, (H, W, 3) float32 RGB [0, 1], SpatialTransform).

    Uses `compute_spatial_transform` dimensions and crop coordinates as the single source of truth
    so forward preprocessing and inverse spatial projection stay bit-exact with Torchvision.
    """
    validate_preprocessing_spec(spec)
    rgb = image.convert("RGB")
    norm_w, norm_h = rgb.size
    spatial_transform = compute_spatial_transform(
        normalized_width=norm_w,
        normalized_height=norm_h,
        spec=spec,
        encoded_width=encoded_width,
        encoded_height=encoded_height,
        exif_transposed=exif_transposed,
    )

    resized = TF.resize(
        rgb,
        [spatial_transform.resized_height, spatial_transform.resized_width],
        interpolation=TF.InterpolationMode.BILINEAR,
    )
    if spec.resize_strategy == "resize_256_center_crop_224":
        crop_left, crop_top, _, _ = spatial_transform.crop_box
        resized = TF.crop(
            resized,
            top=crop_top,
            left=crop_left,
            height=spatial_transform.classifier_height,
            width=spatial_transform.classifier_width,
        )

    rgb_float = np.asarray(resized, dtype=np.float32) / 255.0
    rgb_float = np.clip(rgb_float, 0.0, 1.0)

    tensor = transforms.functional.to_tensor(resized)
    tensor = transforms.functional.normalize(
        tensor,
        mean=list(spec.normalize_mean),
        std=list(spec.normalize_std),
    )
    return tensor.unsqueeze(0), rgb_float, spatial_transform


def preprocess_rgb_batch(
    images_rgb: np.ndarray,
    spec: PreprocessingSpec,
) -> torch.Tensor:
    """Convert an (N, H, W, 3) uint8 or [0, 1] float RGB batch into normalized (N, 3, H, W) tensor.

    Shared by perturbation-based XAI explainers (LIME, SHAP) so explanations reproduce the exact
    normalization applied during standard model inference.
    """
    validate_preprocessing_spec(spec)
    arr = np.asarray(images_rgb)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    target_h, target_w = spec.input_size
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    if tensor.shape[2:] != (target_h, target_w):
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )

    mean = torch.tensor(spec.normalize_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(spec.normalize_std, dtype=torch.float32).view(1, 3, 1, 1)
    return (tensor - mean) / std


def apply_lung_mask_to_image(image: Image.Image, combined_mask: np.ndarray) -> Image.Image:
    """Mask non-lung regions in an RGB image while retaining original geometry."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if combined_mask.shape != rgb.shape[:2]:
        raise ValueError(
            f"Mask shape {combined_mask.shape} does not match image shape {rgb.shape[:2]}."
        )
    mask_3d = (combined_mask > 0).astype(np.uint8)[..., None]
    return Image.fromarray(rgb * mask_3d, mode="RGB")
