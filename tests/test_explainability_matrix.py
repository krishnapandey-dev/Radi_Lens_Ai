"""Tests for all 16 (4 models x 4 techniques) XAI combinations, spatial alignment, and determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.config import EngineConfig
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.explainability.gradcam_plus import explain_gradcam_plus
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.explainability.shap_explainer import explain_shap
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import ModelRegistry
from backend.schemas import XAITechnique


ALL_MODELS = ["resnet18", "densenet121", "vgg16", "davit_tiny"]
ALL_TECHNIQUES = [
    XAITechnique.GRADCAM,
    XAITechnique.GRADCAM_PLUS,
    XAITechnique.LIME,
    XAITechnique.SHAP,
]


@pytest.mark.parametrize("model_id", ALL_MODELS)
@pytest.mark.parametrize("technique", ALL_TECHNIQUES)
def test_16_model_xai_combinations_and_overlay_alignment(
    shared_registry: ModelRegistry,
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
    model_id: str,
    technique: XAITechnique,
) -> None:
    entry = shared_registry.get_model(model_id)
    tensor, rgb_224, tf = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)

    if technique == XAITechnique.GRADCAM:
        res = explain_gradcam(entry, tensor, synthetic_image, target_class_index=1, spatial_transform=tf, save_artifacts=True, artifact_prefix="t16", config=shared_config)
    elif technique == XAITechnique.GRADCAM_PLUS:
        res = explain_gradcam_plus(entry, tensor, synthetic_image, target_class_index=1, spatial_transform=tf, save_artifacts=True, artifact_prefix="t16", config=shared_config)
    elif technique == XAITechnique.LIME:
        res = explain_lime(entry, rgb_224, synthetic_image, target_class_index=1, num_samples=25, spatial_transform=tf, save_artifacts=True, artifact_prefix="t16", config=shared_config)
    else:
        res = explain_shap(entry, rgb_224, synthetic_image, target_class_index=1, max_evals=16, batch_size=8, spatial_transform=tf, save_artifacts=True, artifact_prefix="t16", config=shared_config)

    assert res.status == "success", f"{model_id} + {technique.value} failed: {res.error}"
    assert res.heatmap_shape == (224, 224)
    assert res.min_score is not None and np.isfinite(res.min_score)
    assert res.max_score is not None and np.isfinite(res.max_score)
    assert res.overlay_path is not None and Path(res.overlay_path).is_file()
    assert res.heatmap_path is not None and Path(res.heatmap_path).is_file()

    # Overlays must align back to original image dimensions (320, 240)
    with Image.open(res.overlay_path) as over_img:
        assert over_img.size == synthetic_image.size
    with Image.open(res.heatmap_path) as heat_img:
        assert heat_img.size == synthetic_image.size


def test_lime_and_shap_determinism_with_fixed_seed(
    shared_registry: ModelRegistry,
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    entry = shared_registry.get_model("resnet18")
    _, rgb_224, tf = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)

    l1 = explain_lime(entry, rgb_224, synthetic_image, target_class_index=1, num_samples=25, seed=42, save_artifacts=False, config=shared_config)
    l2 = explain_lime(entry, rgb_224, synthetic_image, target_class_index=1, num_samples=25, seed=42, save_artifacts=False, config=shared_config)
    assert l1.status == "success" and l2.status == "success"
    assert l1.min_score == pytest.approx(l2.min_score)
    assert l1.max_score == pytest.approx(l2.max_score)
    assert l1.mean_abs_score == pytest.approx(l2.mean_abs_score)

    s1 = explain_shap(entry, rgb_224, synthetic_image, target_class_index=1, max_evals=16, batch_size=8, seed=42, save_artifacts=False, config=shared_config)
    s2 = explain_shap(entry, rgb_224, synthetic_image, target_class_index=1, max_evals=16, batch_size=8, seed=42, save_artifacts=False, config=shared_config)
    assert s1.status == "success" and s2.status == "success"
    assert s1.min_score == pytest.approx(s2.min_score)
    assert s1.max_score == pytest.approx(s2.max_score)
    assert s1.mean_abs_score == pytest.approx(s2.mean_abs_score)
