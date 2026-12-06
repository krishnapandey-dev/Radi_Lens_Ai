"""Lightweight, bounded explanation quality evaluation utilities for research diagnostics."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from backend.ml.classification import predict_rgb_batch_probabilities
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


def evaluate_perturbation_sensitivity(
    rgb_224: np.ndarray,
    explain_from_rgb_fn: Callable[[np.ndarray], ExplanationResult],
    noise_std: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure explanation stability/sensitivity under small bounded Gaussian input noise."""
    base_res = explain_from_rgb_fn(rgb_224)
    rng = np.random.default_rng(seed)
    noisy = np.clip(rgb_224 + rng.normal(0.0, noise_std, size=rgb_224.shape), 0.0, 1.0).astype(np.float32)
    pert_res = explain_from_rgb_fn(noisy)

    if base_res.status != "success" or pert_res.status != "success":
        return {"status": "failed", "error": base_res.error or pert_res.error}

    mean_abs_delta = None
    if base_res.mean_abs_score is not None and pert_res.mean_abs_score is not None:
        mean_abs_delta = round(abs(pert_res.mean_abs_score - base_res.mean_abs_score), 6)

    return {
        "status": "success",
        "noise_std": noise_std,
        "seed": seed,
        "base_mean_abs": base_res.mean_abs_score,
        "perturbed_mean_abs": pert_res.mean_abs_score,
        "mean_abs_delta": mean_abs_delta,
        "disclaimer": "Technical sensitivity check only; not clinical faithfulness validation.",
    }


def evaluate_deletion_curve(
    entry: LoadedModelEntry,
    rgb_224: np.ndarray,
    attribution_map: np.ndarray,
    target_class_index: int = 1,
    steps: int = 5,
    preprocessing_spec: PreprocessingSpec | None = None,
) -> dict[str, Any]:
    """Bounded deletion test masking top-k attributed pixels to baseline 0 and tracking target prob."""
    if steps < 2 or steps > 10:
        raise ValueError("steps must be in [2, 10] to bound CPU workload.")
    arr = np.asarray(attribution_map, dtype=np.float32)
    if arr.shape != (224, 224) or not np.isfinite(arr).all():
        raise ValueError("attribution_map must be finite (224, 224).")

    spec = preprocessing_spec or entry.registration.preprocessing
    img_uint8 = np.clip(rgb_224 * 255.0, 0, 255).astype(np.uint8)
    order = np.argsort(arr.reshape(-1))[::-1]
    total_pixels = arr.size

    fractions = np.linspace(0.0, 0.8, steps)
    masked_batch = []
    for frac in fractions:
        k = int(round(float(frac) * total_pixels))
        perturbed = img_uint8.copy().reshape(-1, 3)
        if k > 0:
            perturbed[order[:k]] = 0
        masked_batch.append(perturbed.reshape(224, 224, 3))

    probs = predict_rgb_batch_probabilities(
        entry=entry,
        images_rgb=np.stack(masked_batch, axis=0),
        batch_size=steps,
        preprocessing_spec=spec,
    )[:, target_class_index]

    prob_list = [round(float(p), 6) for p in probs]
    auc = float(np.trapezoid(probs, fractions) / (fractions[-1] - fractions[0]))
    return {
        "steps": steps,
        "masked_fractions": [round(float(f), 4) for f in fractions],
        "target_probabilities": prob_list,
        "normalized_deletion_auc": round(auc, 6),
        "probability_drop": round(prob_list[0] - prob_list[-1], 6),
        "disclaimer": (
            "Experimental deletion curve checks model sensitivity to top attributed pixels; "
            "it does not verify anatomical or clinical lesion accuracy."
        ),
    }
