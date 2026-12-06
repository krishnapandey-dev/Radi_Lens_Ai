"""Single-model and multi-model chest X-ray classification engine."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from backend.ml.preprocessing import preprocess_rgb_batch
from backend.ml.registry import LoadedModelEntry
from backend.ml.security import sanitize_error_message
from backend.schemas import ModelComparison, ModelPrediction, PreprocessingSpec


def predict_single(
    entry: LoadedModelEntry,
    input_tensor: torch.Tensor,
    used_lung_focused_input: bool = False,
    actual_input_used: str = "original_image",
    preprocessing_spec: PreprocessingSpec | None = None,
) -> ModelPrediction:
    """Run eval-mode inference on one loaded classifier and apply its documented decision rule."""
    spec = preprocessing_spec or entry.registration.preprocessing
    t0 = time.perf_counter()
    try:
        with entry.exec_lock:
            entry.model.eval()
            tensor = input_tensor.to(entry.device)
            with torch.inference_mode():
                logits = entry.model(tensor)
                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite logits.")
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        if probs.shape != (2,) or not np.isfinite(probs).all():
            raise ValueError(f"Unexpected probability vector shape/values: {probs}")
        if abs(float(np.sum(probs)) - 1.0) > 1e-4:
            raise ValueError(f"Invalid probability sum: {float(np.sum(probs))}")

        class_to_idx = entry.metadata.class_to_index
        normal_idx = class_to_idx.get("NORMAL", 0)
        pneumonia_idx = class_to_idx.get("PNEUMONIA", 1)

        normal_prob = float(probs[normal_idx])
        pneumonia_prob = float(probs[pneumonia_idx])
        threshold = float(entry.metadata.threshold or entry.registration.default_threshold)

        predicted_class = "PNEUMONIA" if pneumonia_prob >= threshold else "NORMAL"
        confidence = pneumonia_prob if predicted_class == "PNEUMONIA" else normal_prob
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return ModelPrediction(
            model_id=entry.registration.model_id,
            architecture=entry.registration.display_name,
            status="success",
            normal_probability=round(normal_prob, 6),
            pneumonia_probability=round(pneumonia_prob, 6),
            predicted_class=predicted_class,
            confidence=round(confidence, 6),
            applied_threshold=threshold,
            threshold_source=entry.metadata.threshold_source,
            latency_ms=latency_ms,
            model_version=entry.registration.model_version,
            device=entry.device.type,
            used_lung_focused_input=used_lung_focused_input,
            actual_input_used=actual_input_used,
            preprocessing_config=spec,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ModelPrediction(
            model_id=entry.registration.model_id,
            architecture=entry.registration.display_name,
            status="failed",
            applied_threshold=entry.metadata.threshold,
            threshold_source=entry.metadata.threshold_source,
            latency_ms=latency_ms,
            model_version=entry.registration.model_version,
            device=entry.device.type,
            used_lung_focused_input=used_lung_focused_input,
            actual_input_used=actual_input_used,
            preprocessing_config=spec,
            error=sanitize_error_message(exc, f"classification_{entry.registration.model_id}"),
        )


def predict_rgb_batch_probabilities(
    entry: LoadedModelEntry,
    images_rgb: np.ndarray,
    batch_size: int = 16,
    preprocessing_spec: PreprocessingSpec | None = None,
) -> np.ndarray:
    """Batched probability predictor returning (N, 2) [P(NORMAL), P(PNEUMONIA)] probabilities."""
    spec = preprocessing_spec or entry.registration.preprocessing
    tensor = preprocess_rgb_batch(images_rgb, spec)
    n = tensor.shape[0]
    outputs: list[np.ndarray] = []

    class_to_idx = entry.metadata.class_to_index
    normal_idx = class_to_idx.get("NORMAL", 0)
    pneumonia_idx = class_to_idx.get("PNEUMONIA", 1)

    with entry.exec_lock:
        entry.model.eval()
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch = tensor[start : start + batch_size].to(entry.device)
                logits = entry.model(batch)
                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite logits during batched XAI prediction.")
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                if normal_idx != 0 or pneumonia_idx != 1:
                    probs = probs[:, [normal_idx, pneumonia_idx]]
                outputs.append(probs)

    return np.vstack(outputs) if outputs else np.empty((0, 2), dtype=np.float32)


def compare_predictions(
    requested_models: list[str],
    predictions: dict[str, ModelPrediction],
) -> ModelComparison:
    """Summarize cross-model agreement, votes, and probability spread without claiming ensemble accuracy."""
    successful: list[ModelPrediction] = []
    failed: dict[str, str] = {}

    for model_id in requested_models:
        pred = predictions.get(model_id)
        if pred is None:
            failed[model_id] = "Prediction missing."
        elif pred.status == "success":
            successful.append(pred)
        else:
            failed[model_id] = pred.error or "Unknown classification error."

    if not successful:
        return ModelComparison(
            models_requested=requested_models,
            successful_models=[],
            failed_models=failed,
            unanimous_agreement=None,
            consensus_prediction=None,
            disagreement_summary="All requested models failed; no comparison available.",
        )

    vote_counts = {"NORMAL": 0, "PNEUMONIA": 0}
    pneu_probs: list[float] = []
    for pred in successful:
        if pred.predicted_class in vote_counts:
            vote_counts[pred.predicted_class] += 1
        if pred.pneumonia_probability is not None and math.isfinite(pred.pneumonia_probability):
            pneu_probs.append(pred.pneumonia_probability)

    unique_classes = {p.predicted_class for p in successful if p.predicted_class is not None}
    unanimous = len(unique_classes) == 1

    if vote_counts["PNEUMONIA"] > vote_counts["NORMAL"]:
        consensus = "PNEUMONIA"
    elif vote_counts["NORMAL"] > vote_counts["PNEUMONIA"]:
        consensus = "NORMAL"
    else:
        consensus = "TIE"

    disagreement_summary: str | None = None
    if not unanimous:
        breakdown = ", ".join(
            f"{p.model_id}={p.predicted_class} (P={p.pneumonia_probability:.3f}, thr={p.applied_threshold:.2f})"
            for p in successful
            if p.pneumonia_probability is not None and p.applied_threshold is not None
        )
        disagreement_summary = f"Models disagree: {breakdown}."

    return ModelComparison(
        models_requested=requested_models,
        successful_models=[p.model_id for p in successful],
        failed_models=failed,
        unanimous_agreement=unanimous,
        consensus_prediction=consensus,
        vote_counts=vote_counts,
        pneumonia_probability_min=round(min(pneu_probs), 6) if pneu_probs else None,
        pneumonia_probability_max=round(max(pneu_probs), 6) if pneu_probs else None,
        disagreement_summary=disagreement_summary,
    )
