"""Deterministic image-based LIME explanation module with server-bounded budgets."""

from __future__ import annotations

import time

import numpy as np
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.classification import predict_rgb_batch_probabilities
from backend.ml.explainability import finalize_explanation
from backend.ml.registry import LoadedModelEntry
from backend.ml.security import sanitize_error_message
from backend.schemas import ExplanationResult, PreprocessingSpec, XAITechnique


def explain_lime(
    entry: LoadedModelEntry,
    rgb_224: np.ndarray,
    original_image: Image.Image,
    target_class_index: int = 1,
    num_samples: int | None = None,
    n_segments: int = 50,
    batch_size: int | None = None,
    seed: int | None = None,
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    preprocessing_spec: PreprocessingSpec | None = None,
    config: EngineConfig | None = None,
) -> ExplanationResult:
    """Generate deterministic LIME superpixel attributions bounded by EngineConfig ceilings."""
    cfg = config or get_default_config()
    if target_class_index not in (0, 1):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.LIME,
            status="failed",
            explained_target_class="INVALID",
            target_class_index=target_class_index,
            error=f"Invalid target_class_index={target_class_index}; expected 0 or 1.",
        )

    eff_samples = int(num_samples if num_samples is not None else cfg.lime_num_samples)
    eff_batch = int(batch_size if batch_size is not None else cfg.lime_batch_size)
    eff_seed = int(seed if seed is not None else cfg.default_seed)
    target_class_name = entry.metadata.class_names[target_class_index]
    t0 = time.perf_counter()

    if not (cfg.min_lime_samples <= eff_samples <= cfg.max_lime_samples):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.LIME,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            error=(
                f"lime_num_samples={eff_samples} violates server bounds "
                f"[{cfg.min_lime_samples}, {cfg.max_lime_samples}]."
            ),
        )
    if not (1 <= eff_batch <= cfg.max_lime_batch_size):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=XAITechnique.LIME,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            error=f"lime_batch_size={eff_batch} exceeds server maximum ({cfg.max_lime_batch_size}).",
        )

    try:
        img_uint8 = np.clip(rgb_224 * 255.0, 0, 255).astype(np.uint8)
        spec = preprocessing_spec or entry.registration.preprocessing

        def classifier_fn(images: np.ndarray) -> np.ndarray:
            return predict_rgb_batch_probabilities(
                entry=entry,
                images_rgb=images,
                batch_size=eff_batch,
                preprocessing_spec=spec,
            )

        segmenter = SegmentationAlgorithm(
            "slic",
            n_segments=n_segments,
            compactness=10,
            sigma=1,
            start_label=1,
        )
        explainer = lime_image.LimeImageExplainer(random_state=eff_seed)
        with entry.exec_lock:
            explanation = explainer.explain_instance(
                img_uint8,
                classifier_fn=classifier_fn,
                labels=(target_class_index,),
                top_labels=None,
                hide_color=0,
                num_samples=eff_samples,
                batch_size=eff_batch,
                segmentation_fn=segmenter,
                random_seed=eff_seed,
            )

        segments = explanation.segments
        weights_map = np.zeros(segments.shape, dtype=np.float32)
        for seg_id, weight in explanation.local_exp[target_class_index]:
            weights_map[segments == seg_id] = float(weight)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return finalize_explanation(
            model_id=entry.registration.model_id,
            technique=XAITechnique.LIME,
            target_class_name=target_class_name,
            target_class_index=target_class_index,
            raw_map=weights_map,
            original_image=original_image,
            execution_time_ms=elapsed_ms,
            configuration={
                "segmentation": "slic",
                "n_segments": n_segments,
                "num_samples": eff_samples,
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
            technique=XAITechnique.LIME,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            execution_time_ms=round(elapsed_ms, 2),
            error=sanitize_error_message(exc, "xai_lime"),
        )
