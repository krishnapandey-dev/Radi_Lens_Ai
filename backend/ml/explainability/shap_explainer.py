"""Bounded SHAP PartitionExplainer with Image telea-inpainting masker."""

from __future__ import annotations

import time

import numpy as np
import shap
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.classification import predict_rgb_batch_probabilities
from backend.ml.explainability import finalize_explanation
from backend.ml.registry import LoadedModelEntry
from backend.ml.security import sanitize_error_message
from backend.schemas import ExplanationResult, PreprocessingSpec, XAITechnique


def explain_shap(
    entry: LoadedModelEntry,
    rgb_224: np.ndarray,
    original_image: Image.Image,
    target_class_index: int = 1,
    max_evals: int | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    preprocessing_spec: PreprocessingSpec | None = None,
    config: EngineConfig | None = None,
) -> ExplanationResult:
    """Generate bounded SHAP PartitionExplainer attributions for CNN and DaViT models."""
    cfg = config or get_default_config()
    if target_class_index not in (0, 1):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.SHAP,
            status="failed",
            explained_target_class="INVALID",
            target_class_index=target_class_index,
            error=f"Invalid target_class_index={target_class_index}; expected 0 or 1.",
        )

    eff_evals = int(max_evals if max_evals is not None else cfg.shap_max_evals)
    eff_batch = int(batch_size if batch_size is not None else cfg.shap_batch_size)
    eff_seed = int(seed if seed is not None else cfg.default_seed)
    target_class_name = entry.metadata.class_names[target_class_index]
    t0 = time.perf_counter()

    if not (cfg.min_shap_evals <= eff_evals <= cfg.max_shap_evals):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.SHAP,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            error=(
                f"shap_max_evals={eff_evals} violates server bounds "
                f"[{cfg.min_shap_evals}, {cfg.max_shap_evals}]."
            ),
        )
    if not (1 <= eff_batch <= cfg.max_shap_batch_size):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.SHAP,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            error=f"shap_batch_size={eff_batch} exceeds server maximum ({cfg.max_shap_batch_size}).",
        )

    try:
        img_uint8 = np.clip(rgb_224 * 255.0, 0, 255).astype(np.uint8)
        spec = preprocessing_spec or entry.registration.preprocessing

        def predict_fn(images: np.ndarray) -> np.ndarray:
            return predict_rgb_batch_probabilities(
                entry=entry,
                images_rgb=images,
                batch_size=eff_batch,
                preprocessing_spec=spec,
            )

        masker = shap.maskers.Image("inpaint_telea", img_uint8.shape)
        explainer = shap.Explainer(
            predict_fn,
            masker,
            output_names=entry.metadata.class_names,
            seed=eff_seed,
        )
        with entry.exec_lock:
            shap_values = explainer(
                img_uint8[None, ...],
                max_evals=eff_evals,
                batch_size=eff_batch,
                outputs=[target_class_index],
                silent=True,
            )

        raw_map = np.asarray(shap_values.values[0, :, :, :, 0], dtype=np.float32).sum(axis=-1)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return finalize_explanation(
            model_id=entry.registration.model_id,
            technique=XAITechnique.SHAP,
            target_class_name=target_class_name,
            target_class_index=target_class_index,
            raw_map=raw_map,
            original_image=original_image,
            execution_time_ms=elapsed_ms,
            configuration={
                "shap_method": "PartitionExplainer",
                "masker": "Image(inpaint_telea)",
                "max_evals": eff_evals,
                "batch_size": eff_batch,
                "seed": eff_seed,
                "device": entry.device.type,
            },
            save_artifacts=save_artifacts,
            artifact_prefix=artifact_prefix,
            config=cfg,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.SHAP,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            execution_time_ms=round(elapsed_ms, 2),
            error=sanitize_error_message(exc, "xai_shap"),
        )
