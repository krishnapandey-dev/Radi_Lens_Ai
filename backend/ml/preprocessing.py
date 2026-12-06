"""Configurable classifier preprocessing with spatial alignment preservation."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from backend.schemas import PreprocessingSpec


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
) -> tuple[torch.Tensor, np.ndarray]:
    """Return ((1, 3, H, W) normalized tensor, (H, W, 3) float32 RGB image in [0, 1]).

    The float32 RGB array preserves exact pixel alignment with the classifier input tensor
    for Grad-CAM, Grad-CAM++, LIME, and SHAP overlays.
    """
    rgb = image.convert("RGB")
    resized = _build_resize_transform(spec)(rgb)
    rgb_float = np.asarray(resized, dtype=np.float32) / 255.0
    rgb_float = np.clip(rgb_float, 0.0, 1.0)

    tensor = transforms.functional.to_tensor(resized)
    tensor = transforms.functional.normalize(
        tensor,
        mean=list(spec.normalize_mean),
        std=list(spec.normalize_std),
    )
    return tensor.unsqueeze(0), rgb_float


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
