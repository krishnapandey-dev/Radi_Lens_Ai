"""Security helpers: server-side resource budget enforcement and sanitized error messages."""

from __future__ import annotations

import logging
import math
import re

from backend.config import EngineConfig
from backend.schemas import AnalysisMode, AnalysisRequest, PreprocessingSpec, XAITechnique

_DEFAULT_SUPPORTED_INPUT_SIZES: dict[str, tuple[int, int]] = {
    "resnet18": (224, 224),
    "densenet121": (224, 224),
    "vgg16": (224, 224),
    "davit_tiny": (224, 224),
}


logger = logging.getLogger("radilens.ml")

_ABS_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+)+/?|[A-Za-z]:\\(?:[^\\\s]+\\)*[^\\\s]*")

# Abstract estimated computational units per explanation run (not a wall-clock timeout guarantee).
_CAM_ESTIMATED_UNITS = 5


class ResourceBudgetError(ValueError):
    """Raised when an analysis request violates server-defined workload or resource ceilings."""


def sanitize_error_message(exc: Exception | str, context: str = "operation") -> str:
    """Log full diagnostic context internally and strip filesystem paths from external messages."""
    raw = str(exc).strip() or type(exc).__name__ if isinstance(exc, Exception) else str(exc)
    if isinstance(exc, Exception):
        logger.warning("Internal failure in %s: %s: %s", context, type(exc).__name__, raw)
    else:
        logger.warning("Internal failure in %s: %s", context, raw)

    # Remove filesystem paths and collapse whitespace
    cleaned = _ABS_PATH_RE.sub("<path>", raw)
    cleaned = cleaned.splitlines()[0] if cleaned else "Unexpected failure"
    return cleaned[:300]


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


def resolve_requested_models(request: AnalysisRequest, supported_models: list[str]) -> list[str]:
    """Resolve explicit ordered model IDs from a validated AnalysisRequest."""
    if request.mode == AnalysisMode.COMPARATIVE:
        if request.model_ids is not None:
            return [m.value for m in request.model_ids]
        return list(supported_models)
    if request.model_ids is not None:
        return [m.value for m in request.model_ids]
    return [request.primary_model_id.value]


def validate_request_budget(
    request: AnalysisRequest,
    config: EngineConfig,
    supported_models: list[str],
    expected_input_sizes: dict[str, tuple[int, int]] | None = None,
) -> dict[str, int]:
    """Validate request parameters against server-enforced EngineConfig safety limits.

    Returns resolved bounded parameters (`lime_num_samples`, `lime_batch_size`,
    `shap_max_evals`, `shap_batch_size`, `estimated_xai_workload_units`).
    """
    models = resolve_requested_models(request, supported_models)
    if len(models) > config.max_selected_models:
        raise ResourceBudgetError(
            f"Requested {len(models)} models exceeds server maximum ({config.max_selected_models})."
        )

    eff_lime_samples = (
        request.lime_num_samples if request.lime_num_samples is not None else config.lime_num_samples
    )
    if not (config.min_lime_samples <= eff_lime_samples <= config.max_lime_samples):
        raise ResourceBudgetError(
            f"lime_num_samples={eff_lime_samples} is outside allowed server bounds "
            f"[{config.min_lime_samples}, {config.max_lime_samples}]."
        )

    eff_lime_batch = (
        request.lime_batch_size if request.lime_batch_size is not None else config.lime_batch_size
    )
    if eff_lime_batch > config.max_lime_batch_size:
        raise ResourceBudgetError(
            f"lime_batch_size={eff_lime_batch} exceeds server maximum ({config.max_lime_batch_size})."
        )

    eff_shap_evals = (
        request.shap_max_evals if request.shap_max_evals is not None else config.shap_max_evals
    )
    if not (config.min_shap_evals <= eff_shap_evals <= config.max_shap_evals):
        raise ResourceBudgetError(
            f"shap_max_evals={eff_shap_evals} is outside allowed server bounds "
            f"[{config.min_shap_evals}, {config.max_shap_evals}]."
        )

    eff_shap_batch = (
        request.shap_batch_size if request.shap_batch_size is not None else config.shap_batch_size
    )
    if eff_shap_batch > config.max_shap_batch_size:
        raise ResourceBudgetError(
            f"shap_batch_size={eff_shap_batch} exceeds server maximum ({config.max_shap_batch_size})."
        )

    combinations = len(models) * len(request.explanations)
    max_combos = 16 if request.mode == AnalysisMode.DEEP else config.max_explanation_combinations
    if combinations > max_combos:
        raise ResourceBudgetError(
            f"Requested {combinations} model-XAI combinations ({len(models)} models x "
            f"{len(request.explanations)} explanations) exceeds server maximum ({max_combos})."
        )

    per_model_units = 0
    for tech in request.explanations:
        if tech in (XAITechnique.GRADCAM, XAITechnique.GRADCAM_PLUS):
            per_model_units += _CAM_ESTIMATED_UNITS
        elif tech == XAITechnique.LIME:
            per_model_units += eff_lime_samples
        elif tech == XAITechnique.SHAP:
            per_model_units += eff_shap_evals

    estimated_total_units = per_model_units * len(models)
    max_units = (
        max(
            config.max_estimated_xai_workload_units,
            4 * (_CAM_ESTIMATED_UNITS * 2 + eff_lime_samples + eff_shap_evals),
        )
        if request.mode == AnalysisMode.DEEP
        else config.max_estimated_xai_workload_units
    )
    if estimated_total_units > max_units:
        raise ResourceBudgetError(
            f"Estimated XAI workload ({estimated_total_units} units) exceeds server maximum "
            f"({max_units} units)."
        )

    if request.preprocessing_override is not None:
        if not config.allow_preprocessing_override:
            raise ResourceBudgetError(
                "preprocessing_override is disabled by server configuration (allow_preprocessing_override=False)."
            )
        size_map = expected_input_sizes or _DEFAULT_SUPPORTED_INPUT_SIZES
        for mid_enum, override_spec in request.preprocessing_override.items():
            mid = mid_enum.value
            if override_spec.provenance == "verified_from_training":
                raise ResourceBudgetError(
                    f"Callers cannot assign verified_from_training provenance to override for '{mid}'."
                )
            try:
                validate_preprocessing_spec(
                    override_spec,
                    expected_input_size=size_map.get(mid, (224, 224)),
                )
            except ValueError as exc:
                raise ResourceBudgetError(
                    f"Invalid preprocessing_override for '{mid}': {exc}"
                ) from exc

    return {
        "lime_num_samples": eff_lime_samples,
        "lime_batch_size": eff_lime_batch,
        "shap_max_evals": eff_shap_evals,
        "shap_batch_size": eff_shap_batch,
        "explanation_combinations": combinations,
        "estimated_xai_workload_units": estimated_total_units,
    }
