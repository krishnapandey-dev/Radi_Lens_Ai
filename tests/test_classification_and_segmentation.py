"""Tests for classification predictions, comparison, and lung segmentation quality gating."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from backend.config import EngineConfig
from backend.ml.classification import compare_predictions, predict_single
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter
from backend.schemas import ModelPrediction


def test_classification_probabilities_and_comparison(
    shared_registry: ModelRegistry,
    synthetic_image: Image.Image,
) -> None:
    preds: dict[str, ModelPrediction] = {}
    for model_id in shared_registry.supported_models:
        entry = shared_registry.get_model(model_id)
        tensor, _, _ = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)
        pred = predict_single(entry, tensor)
        assert pred.status == "success"
        assert pred.normal_probability is not None and pred.pneumonia_probability is not None
        assert pred.normal_probability + pred.pneumonia_probability == pytest.approx(1.0, abs=1e-4)
        assert pred.predicted_class in ("NORMAL", "PNEUMONIA")
        preds[model_id] = pred

    comp = compare_predictions(shared_registry.supported_models, preds)
    assert comp.successful_models == shared_registry.supported_models
    assert comp.failed_models == {}
    assert comp.pneumonia_probability_min <= comp.pneumonia_probability_max  # type: ignore[operator]


def test_comparison_reports_disagreement_and_failures() -> None:
    fake_preds = {
        "resnet18": ModelPrediction(
            model_id="resnet18",
            architecture="ResNet18",
            status="success",
            normal_probability=0.8,
            pneumonia_probability=0.2,
            predicted_class="NORMAL",
            confidence=0.8,
            applied_threshold=0.5,
        ),
        "densenet121": ModelPrediction(
            model_id="densenet121",
            architecture="DenseNet121",
            status="success",
            normal_probability=0.45,
            pneumonia_probability=0.55,
            predicted_class="PNEUMONIA",
            confidence=0.55,
            applied_threshold=0.4,
        ),
        "vgg16": ModelPrediction(
            model_id="vgg16",
            architecture="VGG16",
            status="failed",
            error="Simulated failure",
        ),
    }
    comp = compare_predictions(["resnet18", "densenet121", "vgg16"], fake_preds)
    assert comp.unanimous_agreement is False
    assert comp.consensus_prediction == "TIE"
    assert "vgg16" in comp.failed_models
    assert comp.disagreement_summary is not None and "Models disagree" in comp.disagreement_summary


def test_segmentation_masks_match_nonsquare_original_dimensions_and_gate_degraded(
    shared_segmenter: LungSegmenter,
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    # 1. Real PSPNet on synthetic ellipse image may produce low/degraded coverage;
    #    dimensions/finiteness/binary checks must still pass and degraded masks are gated.
    bundle = shared_segmenter.segment(
        synthetic_image,
        save_artifacts=True,
        artifact_prefix="test_seg",
    )
    assert bundle.result.status in ("success", "degraded")
    assert bundle.result.original_size == (320, 240)
    assert bundle.result.quality is not None
    assert bundle.result.quality.dimensions_valid is True
    assert bundle.result.quality.values_finite is True
    assert bundle.result.quality.binary_valid is True

    # 2. Deterministic plausible PSPNet logits verify exact (240, 320) mask unpadding & success status
    class _PlausiblePSPNet:
        targets = [f"t{i}" for i in range(4)] + ["Left Lung", "Right Lung"] + [f"t{i}" for i in range(6, 14)]

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            logits = torch.full((1, 14, 512, 512), -10.0, dtype=torch.float32)
            # Inside unpadded 320x240 region mapped onto 512x512 (centered vertically: y in [64..448])
            logits[0, 4, 140:370, 90:210] = 10.0
            logits[0, 5, 140:370, 300:420] = 10.0
            return logits

    seg_plausible = LungSegmenter(config=shared_config)
    seg_plausible._model = _PlausiblePSPNet()  # type: ignore[assignment]
    ok_bundle = seg_plausible.segment(synthetic_image, save_artifacts=True, artifact_prefix="test_seg_ok")
    assert ok_bundle.result.status == "success"
    assert ok_bundle.left_mask is not None and ok_bundle.left_mask.shape == (240, 320)
    assert ok_bundle.right_mask is not None and ok_bundle.right_mask.shape == (240, 320)
    assert ok_bundle.combined_mask is not None and ok_bundle.combined_mask.shape == (240, 320)
    assert ok_bundle.overlay_image is not None and ok_bundle.overlay_image.size == (320, 240)
    assert ok_bundle.lung_focused_image is not None and ok_bundle.lung_focused_image.size == (320, 240)
    assert np.array_equal(
        ok_bundle.combined_mask,
        np.logical_or(ok_bundle.left_mask > 0, ok_bundle.right_mask > 0).astype(np.uint8),
    )


def test_segmentation_failure_handled_explicitly(
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    failing_seg = LungSegmenter(config=shared_config)

    def _boom():
        raise RuntimeError("Simulated PSPNet failure")

    failing_seg._get_model = _boom  # type: ignore[method-assign]
    bundle = failing_seg.segment(synthetic_image, save_artifacts=False)
    assert bundle.result.status == "failed"
    assert "Simulated PSPNet failure" in (bundle.result.error or "")
    assert bundle.combined_mask is None
    assert bundle.left_mask is None
    assert bundle.right_mask is None
