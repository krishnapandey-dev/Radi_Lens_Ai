"""Phase 1.2.A focused regression tests for SCI-001, SCI-002, and SCI-003."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from torchvision import transforms

from backend.config import EngineConfig
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.geometry import compute_spatial_transform, inverse_map_to_original
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.preprocessing import prepare_classifier_inputs, validate_preprocessing_spec
from backend.ml.registry import ModelRegistry
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    ModelId,
    PreprocessingSpec,
    XAITechnique,
)


# ---------------------------------------------------------------------------
# SCI-001: LIME contiguous 0-based superpixel indexing & attribution mapping
# ---------------------------------------------------------------------------


def test_sci001_lime_zero_based_contiguous_first_and_last_superpixels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
        lime_num_samples=80,
        lime_batch_size=16,
    )
    reg = ModelRegistry(config=cfg)
    entry = reg.get_model("resnet18")

    # Build structured textured 224x224 RGB image so SLIC produces multiple regions with non-zero intensity
    yy, xx = np.mgrid[0:224, 0:224]
    base = 120.0 + 40.0 * np.sin(xx / 18.0) * np.cos(yy / 18.0)
    rgb_u8 = np.stack([base, base, base], axis=2).clip(40, 220).astype(np.uint8)
    orig_img = Image.fromarray(rgb_u8, mode="RGB")
    _, rgb_224, tf = prepare_classifier_inputs(orig_img, entry.registration.preprocessing)

    # Run once with real SLIC wrapper logic via Monkeypatched classifier_fn that depends ONLY
    # on first (id=0) and last (id=K-1) superpixels from the exact segments produced inside explain_lime.
    from skimage.segmentation import slic

    expected_raw = slic(
        np.clip(rgb_224 * 255.0, 0, 255).astype(np.uint8),
        n_segments=12,
        compactness=10,
        sigma=1,
        start_label=0,
    )
    _, inv = np.unique(expected_raw, return_inverse=True)
    expected_segments = inv.reshape(expected_raw.shape).astype(np.int32)
    unique_ids = np.unique(expected_segments)
    first_id = int(unique_ids[0])
    last_id = int(unique_ids[-1])
    assert first_id == 0
    assert np.array_equal(unique_ids, np.arange(unique_ids.size, dtype=np.int32))
    assert last_id >= 2

    first_mask = expected_segments == first_id
    last_mask = expected_segments == last_id
    observed_first_states: set[bool] = set()
    observed_last_states: set[bool] = set()

    import backend.ml.explainability.lime_explainer as lime_mod

    def _deterministic_classifier_fn(
        *,
        entry,
        images_rgb: np.ndarray,
        batch_size: int,
        preprocessing_spec: PreprocessingSpec,
    ) -> np.ndarray:
        probs = np.zeros((len(images_rgb), 2), dtype=np.float32)
        for i, img in enumerate(images_rgb):
            # hide_color=0 sets occluded superpixels to 0; unoccluded pixels are >= 40
            m_first = float(np.mean(img[first_mask]))
            m_last = float(np.mean(img[last_mask]))
            observed_first_states.add(m_first > 1.0)
            observed_last_states.add(m_last > 1.0)
            logit_pos = 0.04 * m_first - 0.04 * m_last
            p1 = 1.0 / (1.0 + math.exp(-logit_pos))
            probs[i] = [1.0 - p1, p1]
        return probs

    monkeypatch.setattr(lime_mod, "predict_rgb_batch_probabilities", _deterministic_classifier_fn)

    res = explain_lime(
        entry=entry,
        rgb_224=rgb_224,
        original_image=orig_img,
        target_class_index=1,
        num_samples=80,
        n_segments=12,
        batch_size=16,
        seed=42,
        spatial_transform=tf,
        save_artifacts=True,
        artifact_prefix="sci001_test",
        config=cfg,
    )

    assert res.status == "success"
    assert res.configuration["start_label"] == 0
    assert res.configuration["num_actual_superpixels"] == int(unique_ids.size)
    # Prove BOTH first (0) and last (K-1) superpixels were toggled off & on during perturbation
    assert observed_first_states == {False, True}
    assert observed_last_states == {False, True}

    assert res.raw_artifact_path is not None
    with np.load(res.raw_artifact_path) as data:
        raw_map = data["raw_map_classifier_space"]
        saved_segs = data["slic_segments"]

    assert np.array_equal(saved_segs, expected_segments)
    # Positive weight for first superpixel (0) and negative weight for last superpixel (K-1)
    assert float(np.mean(raw_map[first_mask])) > 0.05
    assert float(np.mean(raw_map[last_mask])) < -0.05


def test_sci001_lime_single_superpixel_uniform_image_handled_explicitly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
        lime_num_samples=20,
        lime_batch_size=10,
    )
    reg = ModelRegistry(config=cfg)
    entry = reg.get_model("resnet18")
    uniform_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    _, rgb_224, tf = prepare_classifier_inputs(uniform_img, entry.registration.preprocessing)

    import backend.ml.explainability.lime_explainer as lime_mod

    monkeypatch.setattr(
        lime_mod,
        "predict_rgb_batch_probabilities",
        lambda *, images_rgb, **_kw: np.tile(np.array([[0.4, 0.6]], dtype=np.float32), (len(images_rgb), 1)),
    )

    res = explain_lime(
        entry=entry,
        rgb_224=rgb_224,
        original_image=uniform_img,
        target_class_index=1,
        num_samples=20,
        n_segments=1,
        batch_size=10,
        seed=42,
        spatial_transform=tf,
        save_artifacts=False,
        config=cfg,
    )
    assert res.status == "success"
    assert res.configuration["num_actual_superpixels"] == 1
    assert any("fewer than 2" in lim for lim in res.scientific_limitations)


# ---------------------------------------------------------------------------
# SCI-002: Secure preprocessing overrides & provenance enforcement
# ---------------------------------------------------------------------------


def test_sci002_unauthorized_preprocessing_override_rejected_before_model_load(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default config keeps allow_preprocessing_override=False
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
    )
    assert cfg.allow_preprocessing_override is False
    reg = ModelRegistry(config=cfg)
    pipeline = RadiLensPipeline(config=cfg, registry=reg)

    def _should_not_acquire(*_a, **_k):
        raise AssertionError("Model must not load when preprocessing_override is unauthorized.")

    monkeypatch.setattr(pipeline.registry, "acquire_model", _should_not_acquire)

    req = AnalysisRequest(
        mode=AnalysisMode.QUICK,
        primary_model_id=ModelId.RESNET18,
        preprocessing_override={
            ModelId.RESNET18: PreprocessingSpec(resize_strategy="resize_256_center_crop_224")
        },
        run_segmentation=False,
        save_artifacts=False,
        is_synthetic_test_input=True,
    )
    resp = pipeline.analyze(synthetic_png_bytes, req, trusted_reviewed_input=True)
    assert resp.status == "failed"
    assert resp.predictions == {}
    assert "request_validation" in resp.operations_summary["failed"]
    assert any("allow_preprocessing_override=False" in e for e in resp.errors)


def test_sci002_authorized_trusted_override_executes_and_records_provenance(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
) -> None:
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
        allow_preprocessing_override=True,
    )
    reg = ModelRegistry(config=cfg)
    pipeline = RadiLensPipeline(config=cfg, registry=reg)

    override_spec = PreprocessingSpec(
        input_size=(224, 224),
        resize_strategy="resize_256_center_crop_224",
        normalize_mean=(0.5, 0.5, 0.5),
        normalize_std=(0.25, 0.25, 0.25),
        notes="Controlled center-crop research experiment",
    )
    resp = pipeline.analyze(
        synthetic_png_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            preprocessing_override={ModelId.RESNET18: override_spec},
            run_segmentation=False,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )

    assert resp.status == "success"
    pred = resp.predictions["resnet18"]
    assert pred.preprocessing_config is not None
    assert pred.preprocessing_config.resize_strategy == "resize_256_center_crop_224"
    assert pred.preprocessing_config.normalize_mean == (0.5, 0.5, 0.5)
    assert pred.preprocessing_config.normalize_std == (0.25, 0.25, 0.25)
    assert pred.preprocessing_config.provenance == "research_override"
    assert "Server-authorized research override applied" in pred.preprocessing_config.notes
    assert len(resp.explanations) == 1
    assert resp.explanations[0].preprocessing_provenance == "research_override"
    assert resp.explanations[0].geometry is not None
    assert resp.explanations[0].geometry.resize_strategy == "resize_256_center_crop_224"


def test_sci002_invalid_normalization_dimensions_and_false_provenance_rejected(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
) -> None:
    # Schema rejects zero/negative/non-finite std/mean and non-positive input_size
    for bad_std in [(0.2, 0.0, 0.2), (0.2, -0.1, 0.2), (0.2, float("nan"), 0.2), (0.2, float("inf"), 0.2)]:
        with pytest.raises(ValidationError):
            PreprocessingSpec(normalize_std=bad_std)  # type: ignore[arg-type]

    for bad_mean in [(float("nan"), 0.5, 0.5), (0.5, float("inf"), 0.5)]:
        with pytest.raises(ValidationError):
            PreprocessingSpec(normalize_mean=bad_mean)  # type: ignore[arg-type]

    for bad_size in [(0, 224), (224, -1)]:
        with pytest.raises(ValidationError):
            PreprocessingSpec(input_size=bad_size)

    # Callers cannot forge verified_from_training provenance or pass empty override map
    with pytest.raises(ValidationError):
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            preprocessing_override={
                ModelId.RESNET18: PreprocessingSpec(provenance="verified_from_training")
            },
        )
    with pytest.raises(ValidationError):
        AnalysisRequest(mode=AnalysisMode.QUICK, preprocessing_override={})

    # Unsupported model dimensions (e.g., 128x128 or 512x512) rejected before loading model
    cfg = EngineConfig(
        outputs_dir=tmp_path / "outputs",
        allow_uncertain_inputs=True,
        allow_preprocessing_override=True,
    )
    pipeline = RadiLensPipeline(config=cfg, registry=ModelRegistry(config=cfg))
    for bad_dims in [(128, 128), (512, 512)]:
        resp = pipeline.analyze(
            synthetic_png_bytes,
            AnalysisRequest(
                mode=AnalysisMode.QUICK,
                primary_model_id=ModelId.RESNET18,
                preprocessing_override={
                    ModelId.RESNET18: PreprocessingSpec(input_size=bad_dims)
                },
                run_segmentation=False,
                save_artifacts=False,
            ),
        trusted_reviewed_input=True,
        )
        assert resp.status == "failed"
        assert "request_validation" in resp.operations_summary["failed"]
        assert any("input_size" in e for e in resp.errors)

    # Direct validate_preprocessing_spec rejects >256 crop target under resize_256_center_crop_224
    with pytest.raises(ValueError, match="cannot exceed 256"):
        validate_preprocessing_spec(
            PreprocessingSpec(input_size=(300, 224), resize_strategy="resize_256_center_crop_224")
        )


# ---------------------------------------------------------------------------
# SCI-003: Exact Torchvision geometric alignment & cropped observed bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "norm_w,norm_h,expected_resized,expected_crop_box",
    [
        (303, 200, (387, 256), (82, 16, 306, 240)),
        (200, 303, (256, 387), (16, 82, 240, 306)),
        (320, 240, (341, 256), (58, 16, 282, 240)),
        (400, 200, (512, 256), (144, 16, 368, 240)),
    ],
)
def test_sci003_exact_torchvision_match_and_forward_inverse_alignment(
    norm_w: int,
    norm_h: int,
    expected_resized: tuple[int, int],
    expected_crop_box: tuple[int, int, int, int],
) -> None:
    spec = PreprocessingSpec(resize_strategy="resize_256_center_crop_224")
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 220, size=(norm_h, norm_w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    # 1. Compare prepare_classifier_inputs tensor bit-for-bit against torchvision Resize(256) + CenterCrop(224)
    tensor_ours, rgb_224, tf = prepare_classifier_inputs(
        img,
        spec,
        encoded_width=norm_h,
        encoded_height=norm_w,
        exif_transposed=True,
    )
    tv_pipeline = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(spec.normalize_mean), std=list(spec.normalize_std)),
        ]
    )
    tensor_tv = tv_pipeline(img).unsqueeze(0)
    assert (tf.resized_width, tf.resized_height) == expected_resized
    assert tf.crop_box == expected_crop_box
    assert tf.exif_transposed is True
    assert torch.allclose(tensor_ours, tensor_tv, atol=1e-6)

    # 2. Landmark round-trip on white-dot test pattern placed strictly inside cropped field
    x0, y0, x1, y1 = tf.observed_region_in_normalized
    lm_x = int(round((x0 + x1) * 0.55))
    lm_y = int(round((y0 + y1) * 0.35))
    dot_arr = np.zeros((norm_h, norm_w, 3), dtype=np.uint8)
    dot_arr[max(0, lm_y - 2) : min(norm_h, lm_y + 3), max(0, lm_x - 2) : min(norm_w, lm_x + 3)] = 255
    _, dot_rgb_224, dot_tf = prepare_classifier_inputs(Image.fromarray(dot_arr, mode="RGB"), spec)

    cy, cx = np.unravel_index(int(np.argmax(dot_rgb_224.mean(axis=2))), (224, 224))
    cam_224 = np.zeros((224, 224), dtype=np.float32)
    cam_224[cy, cx] = 1.0
    aligned, obs_mask = inverse_map_to_original(cam_224, dot_tf, interpolation="continuous")

    obs_vals = np.where(obs_mask, aligned, -1.0)
    rec_y, rec_x = np.unravel_index(int(np.argmax(obs_vals)), obs_vals.shape)
    assert abs(rec_x - lm_x) <= 2.0
    assert abs(rec_y - lm_y) <= 2.0


def test_sci003_observed_region_boundaries_and_unsupported_geometry_rejection() -> None:
    spec = PreprocessingSpec(resize_strategy="resize_256_center_crop_224")

    for w, h in [(303, 200), (200, 303)]:
        tf = compute_spatial_transform(normalized_width=w, normalized_height=h, spec=spec)
        cam = np.ones((224, 224), dtype=np.float32)
        aligned, obs_mask = inverse_map_to_original(cam, tf, interpolation="continuous")

        x0_f, y0_f, x1_f, y1_f = tf.observed_region_in_normalized
        ex0 = int(math.floor(x0_f + 0.5))
        ey0 = int(math.floor(y0_f + 0.5))
        ex1 = int(math.floor(x1_f + 0.5))
        ey1 = int(math.floor(y1_f + 0.5))

        # Pixels outside crop margins must be unobserved (False + NaN)
        assert bool(obs_mask[0, 0]) is False
        assert bool(obs_mask[h - 1, w - 1]) is False
        assert np.isnan(aligned[0, 0])
        assert not np.any(obs_mask[:ey0, :])
        assert not np.any(obs_mask[ey1:, :])
        assert not np.any(obs_mask[:, :ex0])
        assert not np.any(obs_mask[:, ex1:])

        # Exact interior crop box must be observed and finite
        assert np.all(obs_mask[ey0:ey1, ex0:ex1])
        assert np.isfinite(aligned[ey0:ey1, ex0:ex1]).all()

    # Unsupported geometry configs must fail cleanly rather than silently approximating
    with pytest.raises(ValueError, match="positive"):
        compute_spatial_transform(0, 200, spec)
    with pytest.raises(ValueError, match="Unsupported geometry"):
        compute_spatial_transform(
            303,
            200,
            PreprocessingSpec(input_size=(260, 260), resize_strategy="resize_256_center_crop_224"),
        )
