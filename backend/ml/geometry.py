"""Exact forward and inverse geometric mapping between original radiographs and classifier inputs."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torchvision.transforms.functional as TF

from backend.schemas import PreprocessingSpec, SpatialTransform

_RESIZE_SHORT_EDGE = 256


def resolve_forward_geometry(
    normalized_width: int,
    normalized_height: int,
    spec: PreprocessingSpec,
) -> tuple[int, int, tuple[int, int, int, int]]:
    """Compute exact forward resized dimensions and crop box matching Torchvision identically."""
    if normalized_width <= 0 or normalized_height <= 0:
        raise ValueError(
            f"Normalized dimensions must be positive, got ({normalized_width}, {normalized_height})."
        )
    target_h, target_w = spec.input_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Classifier input_size must be positive, got {spec.input_size}.")

    if spec.resize_strategy == "direct_bilinear":
        return target_w, target_h, (0, 0, target_w, target_h)

    if spec.resize_strategy == "resize_256_center_crop_224":
        if target_h > _RESIZE_SHORT_EDGE or target_w > _RESIZE_SHORT_EDGE:
            raise ValueError(
                f"Unsupported geometry: input_size={spec.input_size} exceeds short edge "
                f"{_RESIZE_SHORT_EDGE} for resize_256_center_crop_224."
            )
        # Match torchvision.transforms.Resize(256) + CenterCrop((target_h, target_w)) identically
        resized_h, resized_w = TF._compute_resized_output_size(
            (normalized_height, normalized_width),
            [_RESIZE_SHORT_EDGE],
        )
        crop_top = int(round((resized_h - target_h) / 2.0))
        crop_left = int(round((resized_w - target_w) / 2.0))
        return resized_w, resized_h, (crop_left, crop_top, crop_left + target_w, crop_top + target_h)

    raise ValueError(f"Unsupported resize_strategy: {spec.resize_strategy}")


def compute_spatial_transform(
    normalized_width: int,
    normalized_height: int,
    spec: PreprocessingSpec,
    encoded_width: int | None = None,
    encoded_height: int | None = None,
    exif_transposed: bool = False,
) -> SpatialTransform:
    """Compute forward geometric parameters from orientation-normalized image to classifier input."""
    target_h, target_w = spec.input_size
    if encoded_width is not None and encoded_width <= 0:
        raise ValueError(f"encoded_width must be positive, got {encoded_width}.")
    if encoded_height is not None and encoded_height <= 0:
        raise ValueError(f"encoded_height must be positive, got {encoded_height}.")

    enc_w = encoded_width if encoded_width is not None else normalized_width
    enc_h = encoded_height if encoded_height is not None else normalized_height

    resized_w, resized_h, crop_box = resolve_forward_geometry(
        normalized_width=normalized_width,
        normalized_height=normalized_height,
        spec=spec,
    )
    crop_left, crop_top, crop_right, crop_bottom = crop_box
    scale_x = resized_w / float(normalized_width)
    scale_y = resized_h / float(normalized_height)

    if spec.resize_strategy == "direct_bilinear":
        obs_x0, obs_y0 = 0.0, 0.0
        obs_x1, obs_y1 = float(normalized_width), float(normalized_height)
        obs_frac = 1.0
    else:
        obs_x0 = max(0.0, crop_left / scale_x)
        obs_y0 = max(0.0, crop_top / scale_y)
        obs_x1 = min(float(normalized_width), crop_right / scale_x)
        obs_y1 = min(float(normalized_height), crop_bottom / scale_y)
        obs_area = max(0.0, obs_x1 - obs_x0) * max(0.0, obs_y1 - obs_y0)
        obs_frac = obs_area / float(normalized_width * normalized_height)

    return SpatialTransform(
        encoded_width=enc_w,
        encoded_height=enc_h,
        exif_transposed=exif_transposed,
        normalized_width=normalized_width,
        normalized_height=normalized_height,
        resize_strategy=spec.resize_strategy,
        resized_width=resized_w,
        resized_height=resized_h,
        scale_x=round(scale_x, 6),
        scale_y=round(scale_y, 6),
        crop_box=crop_box,
        padding_box=(0, 0, 0, 0),
        classifier_width=target_w,
        classifier_height=target_h,
        observed_region_in_normalized=(
            round(obs_x0, 4),
            round(obs_y0, 4),
            round(obs_x1, 4),
            round(obs_y1, 4),
        ),
        observed_area_fraction=round(obs_frac, 6),
    )


def compute_bounded_dimensions(
    width: int,
    height: int,
    max_edge: int,
) -> tuple[int, int, bool]:
    """Return aspect-preserving (target_w, target_h, downsampled) capped by max_edge without upscaling."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Dimensions must be positive, got ({width}, {height}).")
    if max_edge <= 0:
        raise ValueError(f"max_edge must be positive, got {max_edge}.")
    longest = max(width, height)
    if longest <= max_edge:
        return width, height, False
    if width >= height:
        return max_edge, max(1, int(round(height * (max_edge / float(width))))) , True
    return max(1, int(round(width * (max_edge / float(height))))), max_edge, True


def inverse_map_to_target_resolution(
    classifier_map: np.ndarray,
    transform: SpatialTransform,
    target_width: int,
    target_height: int,
    interpolation: str = "continuous",
) -> tuple[np.ndarray, np.ndarray]:
    """Project a classifier-space (H_c, W_c) map directly into a (target_height, target_width) frame.

    Used to map directly into a bounded visualization frame without allocating full-resolution arrays,
    and reused identically for full-resolution projection when target == normalized dimensions.
    """
    arr = np.asarray(classifier_map, dtype=np.float32)
    expected_shape = (transform.classifier_height, transform.classifier_width)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Expected classifier-space map of shape {expected_shape}, got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Classifier-space attribution map contains non-finite values.")
    if target_width <= 0 or target_height <= 0:
        raise ValueError(f"Target dimensions must be positive, got ({target_width}, {target_height}).")

    viz_scale_x = target_width / float(transform.normalized_width)
    viz_scale_y = target_height / float(transform.normalized_height)
    x0_f, y0_f, x1_f, y1_f = transform.observed_region_in_normalized

    x0 = max(0, int(math.floor(x0_f * viz_scale_x + 0.5)))
    y0 = max(0, int(math.floor(y0_f * viz_scale_y + 0.5)))
    x1 = min(target_width, int(math.floor(x1_f * viz_scale_x + 0.5)))
    y1 = min(target_height, int(math.floor(y1_f * viz_scale_y + 0.5)))

    obs_w = max(1, x1 - x0)
    obs_h = max(1, y1 - y0)

    cv_interp = cv2.INTER_NEAREST if interpolation == "binary" else cv2.INTER_LINEAR
    mapped_patch = cv2.resize(arr, (obs_w, obs_h), interpolation=cv_interp).astype(np.float32)

    aligned = np.full((target_height, target_width), np.nan, dtype=np.float32)
    aligned[y0:y1, x0:x1] = mapped_patch

    observed_mask = np.zeros((target_height, target_width), dtype=bool)
    observed_mask[y0:y1, x0:x1] = True

    return aligned, observed_mask


def inverse_map_to_original(
    classifier_map: np.ndarray,
    transform: SpatialTransform,
    interpolation: str = "continuous",
) -> tuple[np.ndarray, np.ndarray]:
    """Project a classifier-space (H_c, W_c) map back into orientation-normalized original coordinates.

    Returns:
        (aligned_map, observed_mask)
        - aligned_map: float32 (normalized_height, normalized_width) with np.nan outside observed region.
        - observed_mask: bool (normalized_height, normalized_width), True only inside classifier field.
    """
    return inverse_map_to_target_resolution(
        classifier_map=classifier_map,
        transform=transform,
        target_width=transform.normalized_width,
        target_height=transform.normalized_height,
        interpolation=interpolation,
    )
