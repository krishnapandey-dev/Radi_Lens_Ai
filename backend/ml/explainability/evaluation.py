"""Lightweight, bounded explanation fidelity and spatial stability evaluation utilities."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from backend.ml.classification import predict_rgb_batch_probabilities
from backend.ml.explainability import capture_raw_attribution_maps
from backend.ml.registry import LoadedModelEntry
from backend.schemas import ExplanationResult, PreprocessingSpec


def evaluate_explanation_sanity(raw_map: np.ndarray) -> dict[str, Any]:
    """Compute finiteness, non-degeneracy, and sign distribution diagnostics for an attribution map."""
    arr = np.asarray(raw_map, dtype=np.float32)
    finite = bool(np.isfinite(arr).all())
    if not finite or arr.size == 0:
        return {
            "finite": finite,
            "non_degenerate": False,
            "std": None,
            "dynamic_range": None,
            "positive_fraction": None,
            "negative_fraction": None,
            "zero_fraction": None,
        }

    std_val = float(np.std(arr))
    ptp_val = float(np.max(arr) - np.min(arr))
    pos_frac = float(np.mean(arr > 1e-8))
    neg_frac = float(np.mean(arr < -1e-8))
    zero_frac = float(np.mean(np.abs(arr) <= 1e-8))

    return {
        "finite": True,
        "non_degenerate": bool(std_val > 1e-7 and ptp_val > 1e-7),
        "std": round(std_val, 6),
        "dynamic_range": round(ptp_val, 6),
        "positive_fraction": round(pos_frac, 6),
        "negative_fraction": round(neg_frac, 6),
        "zero_fraction": round(zero_frac, 6),
    }


def compare_spatial_attributions(map_a: np.ndarray, map_b: np.ndarray) -> dict[str, Any]:
    """Compare two aligned signed attribution maps using cosine similarity and normalized L1 difference.

    Explicitly preserves signs and handles zero, constant, non-finite, and mismatched-shape maps.
    """
    a = np.asarray(map_a, dtype=np.float32)
    b = np.asarray(map_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.size == 0:
        raise ValueError(
            f"Incompatible attribution map dimensions: {a.shape} vs {b.shape}; expected matching non-empty 2D maps."
        )
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Attribution maps contain non-finite values.")

    a_flat = a.astype(np.float64).ravel()
    b_flat = b.astype(np.float64).ravel()

    norm_a = float(np.linalg.norm(a_flat))
    norm_b = float(np.linalg.norm(b_flat))
    is_zero_a = norm_a <= 1e-12
    is_zero_b = norm_b <= 1e-12
    is_const_a = float(np.std(a_flat)) <= 1e-12
    is_const_b = float(np.std(b_flat)) <= 1e-12

    degenerate_reason: str | None = None
    if is_zero_a and is_zero_b:
        cosine_sim = 1.0
        degenerate_reason = "both_zero"
    elif is_zero_a or is_zero_b:
        cosine_sim = 0.0
        degenerate_reason = "one_zero"
    else:
        cosine_sim = float(np.clip(np.dot(a_flat, b_flat) / (norm_a * norm_b), -1.0, 1.0))
        if is_const_a or is_const_b:
            degenerate_reason = "constant_map"

    abs_diff = np.abs(a_flat - b_flat)
    denom = float(np.sum(np.abs(a_flat)) + np.sum(np.abs(b_flat)))
    if denom <= 1e-12:
        norm_abs_diff = 0.0
    else:
        norm_abs_diff = float(np.sum(abs_diff) / denom)

    return {
        "map_shape": [int(a.shape[0]), int(a.shape[1])],
        "cosine_similarity": round(cosine_sim, 6),
        "normalized_abs_diff": round(norm_abs_diff, 6),
        "mean_abs_difference": round(float(np.mean(abs_diff)), 6),
        "max_abs_difference": round(float(np.max(abs_diff)), 6),
        "is_zero_a": is_zero_a,
        "is_zero_b": is_zero_b,
        "is_constant_a": is_const_a,
        "is_constant_b": is_const_b,
        "degenerate_reason": degenerate_reason,
    }


def _invoke_with_raw_capture(
    rgb_arr: np.ndarray,
    explain_from_rgb_fn: Callable[[np.ndarray], Any],
) -> tuple[ExplanationResult | None, np.ndarray | None, str | None]:
    """Execute explainer callable and extract raw attribution array directly from memory."""
    with capture_raw_attribution_maps() as captured:
        out = explain_from_rgb_fn(rgb_arr)

    if isinstance(out, tuple) and len(out) == 2:
        res, raw_map = out
        if isinstance(res, ExplanationResult) and res.status != "success":
            return res, None, res.error or "Explanation failed."
        return res if isinstance(res, ExplanationResult) else None, np.asarray(raw_map, dtype=np.float32), None

    if isinstance(out, np.ndarray):
        return None, np.asarray(out, dtype=np.float32), None

    if isinstance(out, ExplanationResult):
        if out.status != "success":
            return out, None, out.error or "Explanation failed."
        if not captured:
            return (
                out,
                None,
                "Raw classifier-space attribution map was not captured in memory.",
            )
        return out, captured[-1], None

    raise TypeError(f"Unsupported explain_from_rgb_fn return type: {type(out).__name__}")


def evaluate_perturbation_sensitivity(
    rgb_224: np.ndarray,
    explain_from_rgb_fn: Callable[[np.ndarray], Any],
    noise_std: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure spatial explanation sensitivity under fixed-seed bounded Gaussian input noise."""
    rgb = np.asarray(rgb_224, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.isfinite(rgb).all():
        raise ValueError(f"Expected finite (H, W, 3) RGB input, got shape {rgb.shape}.")
    if noise_std < 0.0 or not np.isfinite(noise_std):
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std}.")

    base_res, base_map, base_err = _invoke_with_raw_capture(rgb, explain_from_rgb_fn)
    if base_err is not None or base_map is None:
        return {"status": "failed", "error": base_err or "Baseline explanation failed."}

    rng = np.random.default_rng(seed)
    noisy = np.clip(rgb + rng.normal(0.0, noise_std, size=rgb.shape), 0.0, 1.0).astype(np.float32)
    pert_res, pert_map, pert_err = _invoke_with_raw_capture(noisy, explain_from_rgb_fn)
    if pert_err is not None or pert_map is None:
        return {"status": "failed", "error": pert_err or "Perturbed explanation failed."}

    if base_res is not None and pert_res is not None:
        if base_res.model_id != pert_res.model_id:
            return {"status": "failed", "error": "Mismatched model_id between base and perturbed explanations."}
        if base_res.target_class_index != pert_res.target_class_index:
            return {"status": "failed", "error": "Mismatched target_class_index between base and perturbed explanations."}
        if base_res.preprocessing_provenance != pert_res.preprocessing_provenance:
            return {"status": "failed", "error": "Mismatched preprocessing configuration between runs."}

    spatial = compare_spatial_attributions(base_map, pert_map)

    base_mean_abs = (
        base_res.mean_abs_score
        if base_res is not None and base_res.mean_abs_score is not None
        else round(float(np.mean(np.abs(base_map))), 6)
    )
    pert_mean_abs = (
        pert_res.mean_abs_score
        if pert_res is not None and pert_res.mean_abs_score is not None
        else round(float(np.mean(np.abs(pert_map))), 6)
    )

    return {
        "status": "success",
        "coordinate_frame": "classifier_space",
        "noise_std": noise_std,
        "seed": seed,
        **spatial,
        "base_mean_abs": base_mean_abs,
        "perturbed_mean_abs": pert_mean_abs,
        "mean_abs_delta": round(abs(pert_mean_abs - base_mean_abs), 6),
        "disclaimer": (
            "Technical spatial sensitivity check under synthetic Gaussian noise only; "
            "not clinical faithfulness validation."
        ),
    }


def evaluate_deletion_curve(
    entry: LoadedModelEntry,
    rgb_224: np.ndarray,
    attribution_map: np.ndarray,
    target_class_index: int = 1,
    steps: int = 5,
    seed: int = 42,
    preprocessing_spec: PreprocessingSpec | None = None,
) -> dict[str, Any]:
    """Bounded top-attribution deletion test paired with a seeded random-deletion baseline."""
    if steps < 2 or steps > 10:
        raise ValueError("steps must be in [2, 10] to bound CPU workload.")
    if target_class_index not in (0, 1):
        raise ValueError(f"target_class_index must be 0 or 1, got {target_class_index}.")

    rgb = np.asarray(rgb_224, dtype=np.float32)
    if rgb.shape != (224, 224, 3) or not np.isfinite(rgb).all():
        raise ValueError(f"rgb_224 must be finite (224, 224, 3), got {rgb.shape}.")

    arr = np.asarray(attribution_map, dtype=np.float32)
    if arr.shape != (224, 224) or not np.isfinite(arr).all():
        raise ValueError("attribution_map must be finite (224, 224).")

    spec = preprocessing_spec or entry.registration.preprocessing
    img_uint8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    total_pixels = arr.size

    # Top-attribution pixel order (descending) vs fixed-seed random permutation
    top_order = np.argsort(arr.reshape(-1))[::-1]
    rng = np.random.default_rng(seed)
    rand_order = rng.permutation(total_pixels)

    fractions = np.linspace(0.0, 0.8, steps)
    top_batch = []
    rand_batch = []
    for frac in fractions:
        k = int(round(float(frac) * total_pixels))

        p_top = img_uint8.copy().reshape(-1, 3)
        if k > 0:
            p_top[top_order[:k]] = 0
        top_batch.append(p_top.reshape(224, 224, 3))

        p_rand = img_uint8.copy().reshape(-1, 3)
        if k > 0:
            p_rand[rand_order[:k]] = 0
        rand_batch.append(p_rand.reshape(224, 224, 3))

    combined_imgs = np.stack(top_batch + rand_batch, axis=0)
    all_probs = predict_rgb_batch_probabilities(
        entry=entry,
        images_rgb=combined_imgs,
        batch_size=len(combined_imgs),
        preprocessing_spec=spec,
    )[:, target_class_index]

    top_probs = all_probs[:steps]
    rand_probs = all_probs[steps:]

    top_list = [round(float(p), 6) for p in top_probs]
    rand_list = [round(float(p), 6) for p in rand_probs]
    span = float(fractions[-1] - fractions[0])
    top_auc = float(np.trapezoid(top_probs, fractions) / span)
    rand_auc = float(np.trapezoid(rand_probs, fractions) / span)

    return {
        "steps": steps,
        "seed": seed,
        "masked_fractions": [round(float(f), 4) for f in fractions],
        "target_probabilities": top_list,
        "random_baseline_probabilities": rand_list,
        "normalized_deletion_auc": round(top_auc, 6),
        "random_baseline_deletion_auc": round(rand_auc, 6),
        "auc_delta_vs_random": round(rand_auc - top_auc, 6),
        "probability_drop": round(top_list[0] - top_list[-1], 6),
        "random_baseline_probability_drop": round(rand_list[0] - rand_list[-1], 6),
        "disclaimer": (
            "Experimental deletion curve vs. seeded random-deletion baseline checks technical "
            "model sensitivity to top attributed pixels; it does not verify clinical lesion accuracy."
        ),
    }
