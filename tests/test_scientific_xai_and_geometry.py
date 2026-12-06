"""Phase 1.2 scientific tests for spatial inverse mapping, signed LIME/SHAP, metadata, and XAI evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.config import EngineConfig
from backend.ml.explainability import finalize_explanation
from backend.ml.explainability.evaluation import (
    evaluate_deletion_curve,
    evaluate_explanation_sanity,
    evaluate_perturbation_sensitivity,
)
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.explainability.shap_explainer import explain_shap
from backend.ml.geometry import compute_spatial_transform, inverse_map_to_original
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import ModelRegistry
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    ModelId,
    PreprocessingSpec,
    XAITechnique,
)
from tests.test_severity_and_pipeline import _plausible_segmenter


# ── 1. Geometric spatial alignment & inverse mapping ──────────────────────────

@pytest.mark.parametrize(
    "norm_w,norm_h,strategy,expected_obs",
    [
        (300, 300, "direct_bilinear", (0.0, 0.0, 300.0, 300.0)),
        (400, 200, "direct_bilinear", (0.0, 0.0, 400.0, 200.0)),
        (200, 400, "direct_bilinear", (0.0, 0.0, 200.0, 400.0)),
        # Resize(256) on 400x200 -> 512x256 (scale=1.28); CenterCrop(224) -> [144..368, 16..240]
        # Inverse in 400x200: x=[112.5, 287.5], y=[12.5, 187.5]
        (400, 200, "resize_256_center_crop_224", (112.5, 12.5, 287.5, 187.5)),
        # Resize(256) on 200x400 -> 256x512 (scale=1.28); CenterCrop(224) -> [16..240, 144..368]
        (200, 400, "resize_256_center_crop_224", (12.5, 112.5, 187.5, 287.5)),
    ],
)
def test_spatial_transform_observed_bounds_and_landmark_recovery(
    norm_w: int,
    norm_h: int,
    strategy: str,
    expected_obs: tuple[float, float, float, float],
) -> None:
    spec = PreprocessingSpec(resize_strategy=strategy)  # type: ignore[arg-type]
    tf = compute_spatial_transform(
        normalized_width=norm_w,
        normalized_height=norm_h,
        spec=spec,
        encoded_width=norm_h,
        encoded_height=norm_w,
        exif_transposed=True,
    )
    assert tf.exif_transposed is True
    assert tf.observed_region_in_normalized == pytest.approx(expected_obs, abs=1e-3)

    # Place a landmark peak inside classifier coordinates (cy=56, cx=168) -> (25% height, 75% width of crop)
    cam_224 = np.zeros((224, 224), dtype=np.float32)
    cam_224[56, 168] = 1.0

    aligned, observed_mask = inverse_map_to_original(cam_224, tf, interpolation="continuous")
    assert aligned.shape == (norm_h, norm_w)
    assert observed_mask.shape == (norm_h, norm_w)

    x0, y0, x1, y1 = expected_obs
    exp_x = x0 + (168.0 / 224.0) * (x1 - x0)
    exp_y = y0 + (56.0 / 224.0) * (y1 - y0)

    # Find peak inside observed_mask
    obs_values = np.where(observed_mask, aligned, -1.0)
    peak_y, peak_x = np.unravel_index(int(np.argmax(obs_values)), obs_values.shape)
    assert abs(peak_x - exp_x) <= 2.5
    assert abs(peak_y - exp_y) <= 2.5

    if strategy == "resize_256_center_crop_224":
        assert tf.observed_area_fraction < 0.8
        # Regions outside crop must be unobserved (False + NaN), never stretched
        assert bool(observed_mask[0, 0]) is False
        assert np.isnan(aligned[0, 0])


def test_binary_mask_inverse_interpolation_preserves_discrete_values() -> None:
    spec = PreprocessingSpec(resize_strategy="resize_256_center_crop_224")
    tf = compute_spatial_transform(400, 200, spec)
    mask_224 = np.zeros((224, 224), dtype=np.float32)
    mask_224[40:180, 60:160] = 1.0

    aligned_bin, obs = inverse_map_to_original(mask_224, tf, interpolation="binary")
    valid_vals = aligned_bin[obs]
    assert set(np.unique(valid_vals).tolist()).issubset({0.0, 1.0})


# ── 2. Signed attribution & visualization semantics ───────────────────────────

def test_signed_and_zero_attribution_handling_and_artifact_separation(
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    # Signed map with asymmetric magnitudes (+0.8 peak, -0.2 trough, 0.0 center)
    raw_signed = np.zeros((224, 224), dtype=np.float32)
    raw_signed[20:60, 20:60] = 0.8
    raw_signed[150:190, 150:190] = -0.2

    res = finalize_explanation(
        model_id="resnet18",
        technique=XAITechnique.LIME,
        target_class_name="PNEUMONIA",
        target_class_index=1,
        raw_map=raw_signed,
        original_image=synthetic_image,
        execution_time_ms=10.0,
        configuration={},
        attribution_type="signed_contribution",
        save_artifacts=True,
        artifact_prefix="test_signed",
        config=shared_config,
    )
    assert res.attribution_type == "signed_contribution"
    assert res.min_score == pytest.approx(-0.2)
    assert res.max_score == pytest.approx(0.8)
    assert res.configuration["symmetric_scale_abs_max"] == pytest.approx(0.8)
    assert res.positive_map_path is not None and Path(res.positive_map_path).is_file()
    assert res.negative_map_path is not None and Path(res.negative_map_path).is_file()
    assert res.raw_artifact_path is not None and Path(res.raw_artifact_path).is_file()
    assert res.artifact_uri is not None and not res.artifact_uri.startswith("/Users/")

    with np.load(res.raw_artifact_path) as data:
        assert np.allclose(data["raw_map_classifier_space"], raw_signed)
        assert data["aligned_map_original_space"].shape == (240, 320)
        assert data["observed_mask"].dtype == bool

    # Non-negative CAM must NOT fabricate signed positive/negative maps; zero CAM handled safely
    zero_cam = np.zeros((224, 224), dtype=np.float32)
    res_zero = finalize_explanation(
        model_id="resnet18",
        technique=XAITechnique.GRADCAM,
        target_class_name="NORMAL",
        target_class_index=0,
        raw_map=zero_cam,
        original_image=synthetic_image,
        execution_time_ms=5.0,
        configuration={},
        attribution_type="non_negative_activation",
        save_artifacts=True,
        artifact_prefix="test_zero_cam",
        config=shared_config,
    )
    assert res_zero.positive_map_path is None
    assert res_zero.negative_map_path is None
    assert res_zero.quality_metrics is not None
    assert res_zero.quality_metrics["finite"] is True
    assert res_zero.quality_metrics["non_degenerate"] is False


def test_lime_surrogate_fidelity_and_shap_additivity_populated(
    shared_registry: ModelRegistry,
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    entry = shared_registry.get_model("resnet18")
    _, rgb_224, tf = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)

    lime_res = explain_lime(
        entry=entry,
        rgb_224=rgb_224,
        original_image=synthetic_image,
        target_class_index=1,
        num_samples=25,
        spatial_transform=tf,
        save_artifacts=True,
        artifact_prefix="fid_lime",
        config=shared_config,
    )
    assert lime_res.status == "success"
    assert lime_res.attribution_type == "signed_contribution"
    assert lime_res.surrogate_fidelity is not None
    assert "local_r2_score" in lime_res.surrogate_fidelity
    assert lime_res.positive_map_path is not None and lime_res.negative_map_path is not None

    shap_res = explain_shap(
        entry=entry,
        rgb_224=rgb_224,
        original_image=synthetic_image,
        target_class_index=1,
        max_evals=16,
        batch_size=8,
        spatial_transform=tf,
        save_artifacts=True,
        artifact_prefix="fid_shap",
        config=shared_config,
    )
    assert shap_res.status == "success"
    assert shap_res.attribution_type == "signed_contribution"
    assert shap_res.surrogate_fidelity is not None
    assert "additivity_residual" in shap_res.surrogate_fidelity
    assert shap_res.surrogate_fidelity["additivity_residual"] < 1e-3


# ── 3. Evaluation utilities & model parameter counts ──────────────────────────

def test_xai_evaluation_utilities_and_accurate_model_parameter_counts(
    shared_registry: ModelRegistry,
    shared_config: EngineConfig,
    synthetic_image: Image.Image,
) -> None:
    # Accurate parameter vs buffer distinction (Section 18)
    r_meta = shared_registry.inspect_model("resnet18")
    assert r_meta.parameter_count == 11_177_538
    assert r_meta.trainable_parameter_count == 11_177_538
    assert r_meta.registered_buffer_elements == 9_620
    assert r_meta.state_dict_tensor_elements == 11_187_158

    d_meta = shared_registry.inspect_model("densenet121")
    assert d_meta.parameter_count == 6_955_906
    assert d_meta.registered_buffer_elements == 83_769
    assert d_meta.state_dict_tensor_elements == 7_039_675

    entry = shared_registry.get_model("resnet18")
    tensor, rgb_224, tf = prepare_classifier_inputs(synthetic_image, entry.registration.preprocessing)
    cam_res = explain_gradcam(entry, tensor, synthetic_image, target_class_index=1, spatial_transform=tf, save_artifacts=True, artifact_prefix="eval_cam", config=shared_config)
    assert cam_res.raw_artifact_path is not None
    with np.load(cam_res.raw_artifact_path) as data:
        raw_cam = data["raw_map_classifier_space"]

    sanity = evaluate_explanation_sanity(raw_cam)
    assert sanity["finite"] is True
    del_metrics = evaluate_deletion_curve(entry, rgb_224, raw_cam, target_class_index=1, steps=4)
    assert len(del_metrics["target_probabilities"]) == 4

    sens = evaluate_perturbation_sensitivity(
        rgb_224,
        lambda arr: explain_lime(entry, arr, synthetic_image, target_class_index=1, num_samples=15, seed=42, save_artifacts=False, config=shared_config),
    )
    assert sens["status"] == "success"


# ── 4. Attribution-coverage proxy separation ──────────────────────────────────

def test_attribution_coverage_proxy_remains_separate_from_clinical_severity(
    research_config: EngineConfig,
    synthetic_png_bytes: bytes,
) -> None:
    pipeline = RadiLensPipeline(
        config=research_config,
        registry=ModelRegistry(config=research_config),
        segmenter=_plausible_segmenter(research_config),
    )
    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=True,
            compute_attribution_proxy=True,
            attribution_proxy_threshold=0.5,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert resp.status == "success"
    assert resp.severity is not None
    assert resp.severity.affected_lung_percentage is None
    assert resp.severity.rale_inspired_score_out_of_16 is None
    assert resp.severity.severity_category == "UNAVAILABLE_EXPERIMENTAL"
    assert resp.severity.attribution_proxy is not None
    assert resp.severity.attribution_proxy.experimental is True
    assert resp.severity.attribution_proxy.methodology_verified is False
    assert 0.0 <= resp.severity.attribution_proxy.attribution_lung_coverage_fraction <= 1.0
