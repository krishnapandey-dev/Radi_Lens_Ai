"""Phase 1.2.B focused regression tests for SCI-004, SCI-005, and SCI-006."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.config import EngineConfig
from backend.ml.explainability import finalize_explanation
from backend.ml.geometry import compute_spatial_transform
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.registry import ModelRegistry
from backend.ml.severity import ExperimentalAffectedAreaAssessor, compute_attribution_coverage_proxy
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    ModelId,
    PreprocessingSpec,
    XAITechnique,
)
from tests.test_severity_and_pipeline import _plausible_segmenter


# ---------------------------------------------------------------------------
# SCI-004: Artifact-independent attribution coverage proxy & reporting
# ---------------------------------------------------------------------------


def test_sci004_attribution_proxy_works_without_artifact_persistence_and_matches_saved(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
    )
    reg = ModelRegistry(config=cfg)
    pipeline = RadiLensPipeline(
        config=cfg,
        registry=reg,
        segmenter=_plausible_segmenter(cfg),
    )

    resp_saved = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=True,
            compute_attribution_proxy=True,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )

    # Ensure pipeline does not touch np.load when save_artifacts=False
    import backend.ml.pipeline as pipeline_mod

    monkeypatch.setattr(
        pipeline_mod.np,
        "load",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("np.load must not be called")),
    )

    resp_unsaved = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=False,
            compute_attribution_proxy=True,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )

    assert resp_saved.status == "success"
    assert resp_unsaved.status == "success"
    assert resp_unsaved.explanations[0].raw_artifact_path is None
    assert "attribution_proxy" in resp_unsaved.operations_summary["executed"]
    assert resp_saved.severity is not None and resp_unsaved.severity is not None
    assert resp_unsaved.severity.attribution_proxy == resp_saved.severity.attribution_proxy
    assert resp_unsaved.severity.attribution_proxy is not None

    # When segmentation is disabled, unavailable proxy is explicitly reported in skipped + warnings
    resp_no_seg = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=False,
            save_artifacts=False,
            compute_attribution_proxy=True,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    assert "attribution_proxy" in resp_no_seg.operations_summary["skipped"]
    assert any("attribution coverage proxy unavailable" in w for w in resp_no_seg.warnings)


def test_sci004_artifact_save_failure_preserves_attribution_proxy_calculation(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
    )
    pipeline = RadiLensPipeline(
        config=cfg,
        registry=ModelRegistry(config=cfg),
        segmenter=_plausible_segmenter(cfg),
    )

    # Baseline valid proxy with normal saving
    baseline = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=True,
            compute_attribution_proxy=True,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )

    import backend.ml.explainability as explain_mod

    monkeypatch.setattr(
        explain_mod.np,
        "savez_compressed",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("Simulated disk full in /internal/xai")),
    )

    with_io_err = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.DETAILED,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=True,
            compute_attribution_proxy=True,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )

    assert with_io_err.status == "success"
    assert with_io_err.explanations[0].status == "success"
    assert "artifact_save_error" in with_io_err.explanations[0].configuration
    assert any("artifact save skipped" in w for w in with_io_err.warnings)
    assert with_io_err.severity is not None and baseline.severity is not None
    assert with_io_err.severity.attribution_proxy == baseline.severity.attribution_proxy
    assert "attribution_proxy" in with_io_err.operations_summary["executed"]


# ---------------------------------------------------------------------------
# SCI-005: Strict candidate-mask validation & provenance
# ---------------------------------------------------------------------------


def test_sci005_rejects_malformed_nonbinary_misaligned_and_undocumented_masks() -> None:
    assessor = ExperimentalAffectedAreaAssessor()
    lung = np.zeros((10, 10), dtype=np.uint8)
    lung[2:8, 2:8] = 1  # 36 foreground pixels

    # 1. Probabilistic float mask rejected
    prob_cand = np.zeros((10, 10), dtype=np.float32)
    prob_cand[2:5, 2:5] = 0.7
    r_prob = assessor.evaluate(lung, candidate_region_mask=prob_cand, candidate_mask_source="prob_map")
    assert r_prob.status == "failed"
    assert r_prob.error is not None and "binary" in r_prob.error.lower()

    # 2. Multi-level uint8 mask (e.g. {0, 255} or {0, 2}) rejected
    lvl_cand = np.zeros((10, 10), dtype=np.uint8)
    lvl_cand[2:5, 2:5] = 255
    r_lvl = assessor.evaluate(lung, candidate_region_mask=lvl_cand, candidate_mask_source="mask_255")
    assert r_lvl.status == "failed"

    # 3. Non-finite mask rejected
    nan_cand = np.zeros((10, 10), dtype=np.float32)
    nan_cand[3, 3] = np.nan
    r_nan = assessor.evaluate(lung, candidate_region_mask=nan_cand, candidate_mask_source="nan_mask")
    assert r_nan.status == "failed"

    # 4. Non-2D mask rejected
    r_3d = assessor.evaluate(
        lung,
        candidate_region_mask=np.zeros((10, 10, 1), dtype=np.uint8),
        candidate_mask_source="roi_3d",
    )
    assert r_3d.status == "failed"
    assert r_3d.error is not None and "2D" in r_3d.error

    # 5. Shape mismatch rejected
    r_shape = assessor.evaluate(
        lung,
        candidate_region_mask=np.ones((8, 8), dtype=np.uint8),
        candidate_mask_source="wrong_shape",
    )
    assert r_shape.status == "failed"

    # 6. Missing or whitespace candidate_mask_source provenance rejected
    valid_cand = np.zeros((10, 10), dtype=bool)
    valid_cand[2:5, 2:5] = True
    assert assessor.evaluate(lung, candidate_region_mask=valid_cand, candidate_mask_source=None).status == "failed"
    assert assessor.evaluate(lung, candidate_region_mask=valid_cand, candidate_mask_source="   ").status == "failed"

    # 7. Matching dimensions but mismatched coordinate frame rejected
    r_frame = assessor.evaluate(
        lung,
        candidate_region_mask=valid_cand,
        candidate_mask_source="external_roi",
        lung_coordinate_frame="original_normalized_image",
        candidate_coordinate_frame="classifier_224x224",
    )
    assert r_frame.status == "failed"
    assert r_frame.error is not None and "Coordinate frame mismatch" in r_frame.error

    # 8. Non-binary lung mask rejected
    bad_lung = lung.astype(np.float32) * 0.5
    assert assessor.evaluate(bad_lung, candidate_region_mask=valid_cand, candidate_mask_source="roi").status == "failed"


def test_sci005_valid_binary_encodings_compute_exact_overlap_and_preserve_separation() -> None:
    assessor = ExperimentalAffectedAreaAssessor()
    lung = np.zeros((10, 10), dtype=np.uint8)
    lung[2:8, 2:8] = 1  # 36 px

    # Test bool, uint8 {0,1}, and exact float {0.0, 1.0} encodings
    base = np.zeros((10, 10), dtype=bool)
    base[2:5, 2:5] = True  # 9 inside lung
    base[0:2, 0:2] = True  # 4 outside lung
    for cand in (base, base.astype(np.uint8), base.astype(np.float32)):
        res = assessor.evaluate(
            lung,
            candidate_region_mask=cand,
            candidate_mask_source="  radiologist_roi_v1  ",
            lung_coordinate_frame="original_normalized_image",
            candidate_coordinate_frame="original_normalized_image",
        )
        assert res.status == "success"
        assert res.affected_lung_percentage == pytest.approx(25.0)
        assert res.candidate_mask_source == "radiologist_roi_v1"
        assert res.rale_inspired_score_out_of_16 is None
        assert res.severity_category == "UNAVAILABLE_EXPERIMENTAL"
        assert res.attribution_proxy is None


# ---------------------------------------------------------------------------
# SCI-006: Bounded XAI visualization memory & frame separation
# ---------------------------------------------------------------------------


def test_sci006_large_image_bounded_visualization_avoids_fullres_allocations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        max_xai_visualization_edge=1024,
    )
    orig_w, orig_h = 2048, 1536
    large_img = Image.new("RGB", (orig_w, orig_h), color=(90, 110, 100))
    spec = PreprocessingSpec(resize_strategy="resize_256_center_crop_224")
    tf = compute_spatial_transform(orig_w, orig_h, spec)

    raw_signed = np.zeros((224, 224), dtype=np.float32)
    raw_signed[30:90, 40:100] = 0.75
    raw_signed[130:180, 130:180] = -0.35

    import backend.ml.geometry as geom_mod

    cv2_resize_targets: list[tuple[int, int]] = []
    orig_cv2_resize = geom_mod.cv2.resize

    def _spy_cv2_resize(src, dsize, *args, **kwargs):
        cv2_resize_targets.append(tuple(dsize))
        return orig_cv2_resize(src, dsize, *args, **kwargs)

    monkeypatch.setattr(geom_mod.cv2, "resize", _spy_cv2_resize)

    res = finalize_explanation(
        model_id="resnet18",
        technique=XAITechnique.LIME,
        target_class_name="PNEUMONIA",
        target_class_index=1,
        raw_map=raw_signed,
        original_image=large_img,
        execution_time_ms=12.0,
        configuration={"seed": 42},
        attribution_type="signed_contribution",
        spatial_transform=tf,
        save_artifacts=True,
        artifact_prefix="sci006_large",
        config=cfg,
    )

    assert res.status == "success"
    # Original image object untouched & full transform preserved
    assert large_img.size == (2048, 1536)
    assert res.geometry is not None
    assert (res.geometry.normalized_width, res.geometry.normalized_height) == (2048, 1536)

    # No resize target inside visualization exceeded 1024px longest edge
    assert cv2_resize_targets
    assert all(max(w, h) <= 1024 for w, h in cv2_resize_targets)

    # Bounded metadata recorded accurately
    assert res.configuration["visualization_coordinate_frame"] == "bounded_normalized_image"
    assert res.configuration["visualization_dimensions"] == [1024, 768]
    assert res.configuration["original_dimensions"] == [2048, 1536]
    assert res.configuration["downsampled_for_visualization"] is True

    # Generated PNGs are bounded to (1024, 768)
    assert res.overlay_path is not None and res.positive_map_path is not None and res.negative_map_path is not None
    with Image.open(res.overlay_path) as ov:
        assert ov.size == (1024, 768)

    # NPZ stores bounded visualization array + full classifier space without full-res original array
    assert res.raw_artifact_path is not None
    with np.load(res.raw_artifact_path) as data:
        assert data["raw_map_classifier_space"].shape == (224, 224)
        assert data["aligned_map_visualization_space"].shape == (768, 1024)
        assert data["observed_mask_visualization_space"].shape == (768, 1024)
        assert bool(data["downsampled_for_visualization"][0]) is True
        assert str(data["visualization_coordinate_frame"][0]) == "bounded_normalized_image"
        assert "aligned_map_original_space" not in data

    # When save_artifacts=False, zero visualization inverse maps are allocated at all
    cv2_resize_targets.clear()
    res_nosave = finalize_explanation(
        model_id="resnet18",
        technique=XAITechnique.LIME,
        target_class_name="PNEUMONIA",
        target_class_index=1,
        raw_map=raw_signed,
        original_image=large_img,
        execution_time_ms=10.0,
        configuration={"seed": 42},
        attribution_type="signed_contribution",
        spatial_transform=tf,
        save_artifacts=False,
        config=cfg,
    )
    assert cv2_resize_targets == []
    assert res_nosave.min_score == pytest.approx(-0.35, abs=1e-5)
    assert res_nosave.max_score == pytest.approx(0.75, abs=1e-5)

    # Scientific attribution coverage proxy computes in full mask space independently of visualization cap
    lung_full = np.ones((1536, 2048), dtype=np.uint8)
    proxy_a = compute_attribution_coverage_proxy(
        combined_lung_mask=lung_full,
        raw_attribution_map=raw_signed,
        transform=tf,
        model_id="resnet18",
        technique=XAITechnique.LIME,
        target_class="PNEUMONIA",
        threshold=0.5,
    )
    assert proxy_a.attribution_lung_coverage_fraction > 0.0


def test_sci006_small_image_preserves_original_resolution_and_signed_semantics(
    tmp_path: Path,
    synthetic_image: Image.Image,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        max_xai_visualization_edge=1024,
    )
    raw_signed = np.zeros((224, 224), dtype=np.float32)
    raw_signed[20:70, 20:70] = 0.6
    raw_signed[140:190, 140:190] = -0.3

    res = finalize_explanation(
        model_id="resnet18",
        technique=XAITechnique.LIME,
        target_class_name="PNEUMONIA",
        target_class_index=1,
        raw_map=raw_signed,
        original_image=synthetic_image,
        execution_time_ms=8.0,
        configuration={},
        attribution_type="signed_contribution",
        save_artifacts=True,
        artifact_prefix="sci006_small",
        config=cfg,
    )

    assert res.configuration["visualization_coordinate_frame"] == "normalized_original_image"
    assert res.configuration["visualization_dimensions"] == [320, 240]
    assert res.configuration["downsampled_for_visualization"] is False
    assert res.configuration["symmetric_scale_abs_max"] == pytest.approx(0.6, abs=1e-5)
    assert res.raw_artifact_path is not None
    with np.load(res.raw_artifact_path) as data:
        assert data["aligned_map_original_space"].shape == (240, 320)
        assert data["aligned_map_visualization_space"].shape == (240, 320)
        assert bool(data["downsampled_for_visualization"][0]) is False
