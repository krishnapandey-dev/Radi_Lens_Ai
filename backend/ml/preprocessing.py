"""Configurable classifier preprocessing with spatial transform tracking."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from backend.ml.geometry import compute_spatial_transform
from backend.schemas import PreprocessingSpec, SpatialTransform


def _build_resize_transform(spec: PreprocessingSpec) -> transforms.Compose:
    h, w = spec.input_size
    if spec.resize_strategy == "direct_bilinear":
        return transforms.Compose([
            transforms.Resize((h, w), interpolation=transforms.InterpolationMode.BILINEAR),
        ])
    if spec.resize_strategy == "resize_256_center_crop_224":
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop((h, w)),
        ])
    raise ValueError(f"Unsupported resize_strategy: {spec.resize_strategy}")


def prepare_classifier_inputs(
    image: Image.Image,
    spec: PreprocessingSpec,
    encoded_width: int | None = None,
    encoded_height: int | None = None,
    exif_transposed: bool = False,
) -> tuple[torch.Tensor, np.ndarray, SpatialTransform]:
    """Return ((1, 3, H, W) tensor, (H, W, 3) float32 RGB [0, 1], SpatialTransform).

    Maintains exact forward and inverse coordinate geometry between the orientation-normalized
    original image and the 224x224 classifier input.
    """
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

    resized = _build_resize_transform(spec)(rgb)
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
