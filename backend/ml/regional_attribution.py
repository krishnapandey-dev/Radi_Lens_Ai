"""Numerical regional lung attribution analysis using aligned anatomical masks."""

from __future__ import annotations

import numpy as np

from backend.ml.geometry import inverse_map_to_original
from backend.schemas import (
    RegionalLungAttribution,
    SpatialTransform,
    XAITechnique,
)


def partition_lung_quadrants(
    left_mask: np.ndarray,
    right_mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, str]:
    """Partition anatomical left/right lung masks into strictly non-overlapping quadrants.

    Returns (quadrants_dict, left_region, right_region, combined_bool, orientation_desc).
    """
    left_raw = np.asarray(left_mask) > 0
    right_raw = np.asarray(right_mask) > 0
    combined_bool = left_raw | right_raw
    h, w = combined_bool.shape

    overlap = left_raw & right_raw
    yy, xx = np.mgrid[0:h, 0:w]
    left_xs = np.where(left_raw)[1]
    right_xs = np.where(right_raw)[1]
    left_cx = float(np.mean(left_xs)) if left_xs.size > 0 else float(w * 0.75)
    right_cx = float(np.mean(right_xs)) if right_xs.size > 0 else float(w * 0.25)
    orientation_desc = (
        "radiological_frontal (image_left=patient_right, image_right=patient_left)"
        if left_cx >= right_cx
        else "non_standard_lateralized_masks"
    )
    if np.any(overlap):
        mid_x = 0.5 * (left_cx + right_cx)
        assign_left = (xx >= mid_x) if left_cx >= right_cx else (xx <= mid_x)
        left_region = (left_raw & ~overlap) | (overlap & assign_left)
        right_region = (right_raw & ~overlap) | (overlap & ~assign_left)
    else:
        left_region = left_raw
        right_region = right_raw

    left_ys = np.where(left_region)[0]
    right_ys = np.where(right_region)[0]
    left_ymid = 0.5 * (float(left_ys.min()) + float(left_ys.max())) if left_ys.size > 0 else h / 2.0
    right_ymid = 0.5 * (float(right_ys.min()) + float(right_ys.max())) if right_ys.size > 0 else h / 2.0

    quadrants = {
        "Right Upper Lung": right_region & (yy <= right_ymid),
        "Right Lower Lung": right_region & (yy > right_ymid),
        "Left Upper Lung": left_region & (yy <= left_ymid),
        "Left Lower Lung": left_region & (yy > left_ymid),
    }
    return quadrants, left_region, right_region, combined_bool, orientation_desc


def _safe_region_coverage(
    region_mask: np.ndarray,
    active_mask: np.ndarray,
) -> float | None:
    pixels = int(np.sum(region_mask))
    if pixels == 0:
        return None
    return round(float(np.sum(region_mask & active_mask) / pixels), 6)


def compute_regional_lung_attribution(
    *,
    left_mask: np.ndarray | None,
    right_mask: np.ndarray | None,
    raw_attribution_map: np.ndarray | None,
    transform: SpatialTransform | None,
    model_id: str,
    technique: XAITechnique,
    explained_target_class: str,
    attribution_type: str,
    attention_threshold: float = 0.5,
) -> RegionalLungAttribution:
    """Compute regional positive attribution contributions from raw numerical XAI maps and lung masks.

    Never computes metrics from rendered RGB heatmap images.
    """
    norm_type = (
        "signed_contribution"
        if attribution_type == "signed_contribution"
        else "non_negative_activation"
    )

    if left_mask is None or right_mask is None:
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            unavailable_reason="Anatomical left/right lung masks are unavailable.",
        )

    if raw_attribution_map is None or transform is None:
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            unavailable_reason="Raw numerical attribution map or spatial transform is unavailable.",
        )

    left_raw = np.asarray(left_mask) > 0
    right_raw = np.asarray(right_mask) > 0
    if left_raw.ndim != 2 or right_raw.ndim != 2 or left_raw.shape != right_raw.shape:
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            unavailable_reason="Anatomical lung masks have incompatible or non-2D dimensions.",
        )

    combined_bool = left_raw | right_raw
    if not np.any(combined_bool):
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            unavailable_reason="Combined lung mask is empty.",
        )

    h, w = combined_bool.shape
    arr = np.asarray(raw_attribution_map, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            unavailable_reason="Raw attribution map is non-2D or contains non-finite values.",
        )

    aligned, observed_mask = inverse_map_to_original(arr, transform, interpolation="continuous")
    if aligned.shape != (h, w):
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            unavailable_reason="Aligned attribution map shape does not match lung mask shape.",
        )

    aligned = np.where(observed_mask, np.nan_to_num(aligned, nan=0.0), 0.0)

    quadrants, left_region, right_region, combined_bool, orientation_desc = partition_lung_quadrants(
        left_raw, right_raw
    )
    right_upper = quadrants["Right Upper Lung"]
    right_lower = quadrants["Right Lower Lung"]
    left_upper = quadrants["Left Upper Lung"]
    left_lower = quadrants["Left Lower Lung"]

    # Separate positive vs negative attribution evidence.
    if norm_type == "signed_contribution":
        pos_map = np.maximum(aligned, 0.0)
        neg_map = np.maximum(-aligned, 0.0)
        pos_scale = max(float(np.max(np.abs(arr))), 1e-8)
        norm_pos = np.clip(pos_map / pos_scale, 0.0, 1.0)
    else:
        pos_map = np.maximum(aligned, 0.0)
        neg_map = None
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        span = max(hi - lo, 1e-8)
        norm_pos = np.clip((pos_map - lo) / span, 0.0, 1.0)

    total_pos_mass = float(np.sum(pos_map))
    lung_pos_mass = float(np.sum(pos_map[combined_bool]))
    outside_pos_mass = float(np.sum(pos_map[~combined_bool]))

    if total_pos_mass <= 1e-12 or lung_pos_mass <= 1e-12:
        return RegionalLungAttribution(
            status="unavailable",
            model_id=model_id,
            technique=technique,
            explained_target_class=explained_target_class,
            attribution_type=norm_type,
            anatomical_orientation=orientation_desc,
            inside_lung_fraction=0.0 if total_pos_mass > 1e-12 else None,
            outside_lung_fraction=1.0 if total_pos_mass > 1e-12 else None,
            unavailable_reason="Zero positive attribution mass inside the segmented lung masks.",
        )

    inside_frac = lung_pos_mass / total_pos_mass
    outside_frac = outside_pos_mass / total_pos_mass

    lu_mass = float(np.sum(pos_map[left_upper]))
    ll_mass = float(np.sum(pos_map[left_lower]))
    ru_mass = float(np.sum(pos_map[right_upper]))
    rl_mass = float(np.sum(pos_map[right_lower]))

    left_frac = (lu_mass + ll_mass) / lung_pos_mass
    right_frac = (ru_mass + rl_mass) / lung_pos_mass
    lu_frac = lu_mass / lung_pos_mass
    ll_frac = ll_mass / lung_pos_mass
    ru_frac = ru_mass / lung_pos_mass
    rl_frac = rl_mass / lung_pos_mass

    region_masses = {
        "Right Upper Lung": ru_mass,
        "Right Lower Lung": rl_mass,
        "Left Upper Lung": lu_mass,
        "Left Lower Lung": ll_mass,
    }
    highest_region = max(region_masses.items(), key=lambda item: item[1])[0]

    active_mask = observed_mask & (norm_pos >= attention_threshold)

    has_neg = False
    left_neg_frac: float | None = None
    right_neg_frac: float | None = None
    if neg_map is not None:
        lung_neg_mass = float(np.sum(neg_map[combined_bool]))
        if lung_neg_mass > 1e-12:
            has_neg = True
            left_neg_frac = round(float(np.sum(neg_map[left_region]) / lung_neg_mass), 6)
            right_neg_frac = round(float(np.sum(neg_map[right_region]) / lung_neg_mass), 6)

    return RegionalLungAttribution(
        status="success",
        model_id=model_id,
        technique=technique,
        explained_target_class=explained_target_class,
        attribution_type=norm_type,
        anatomical_orientation=orientation_desc,
        left_lung_contribution_fraction=round(left_frac, 6),
        right_lung_contribution_fraction=round(right_frac, 6),
        left_upper_contribution_fraction=round(lu_frac, 6),
        left_lower_contribution_fraction=round(ll_frac, 6),
        right_upper_contribution_fraction=round(ru_frac, 6),
        right_lower_contribution_fraction=round(rl_frac, 6),
        highest_attribution_region=highest_region,
        inside_lung_fraction=round(inside_frac, 6),
        outside_lung_fraction=round(outside_frac, 6),
        combined_lung_attention_coverage=_safe_region_coverage(combined_bool, active_mask),
        left_lung_attention_coverage=_safe_region_coverage(left_region, active_mask),
        right_lung_attention_coverage=_safe_region_coverage(right_region, active_mask),
        left_upper_attention_coverage=_safe_region_coverage(left_upper, active_mask),
        left_lower_attention_coverage=_safe_region_coverage(left_lower, active_mask),
        right_upper_attention_coverage=_safe_region_coverage(right_upper, active_mask),
        right_lower_attention_coverage=_safe_region_coverage(right_lower, active_mask),
        has_negative_evidence=has_neg,
        left_lung_negative_fraction=left_neg_frac,
        right_lung_negative_fraction=right_neg_frac,
    )
