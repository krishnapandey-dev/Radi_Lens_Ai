"""Explainable AI utilities supporting exact spatial inverse mapping and signed visualizations."""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Literal

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from backend.config import EngineConfig, PROJECT_ROOT, get_default_config
from backend.ml.geometry import (
    compute_bounded_dimensions,
    compute_spatial_transform,
    inverse_map_to_target_resolution,
)
from backend.ml.registry import LoadedModelEntry
from backend.ml.security import sanitize_error_message
from backend.schemas import (
    ExplanationResult,
    PreprocessingSpec,
    SpatialTransform,
    XAITechnique,
)


_GLOBAL_XAI_LOCK = RLock()
_ACTIVE_RAW_MAP_SINK: ContextVar[list[np.ndarray] | None] = ContextVar(
    "_ACTIVE_RAW_MAP_SINK", default=None
)


@contextmanager
def capture_raw_attribution_maps() -> Iterator[list[np.ndarray]]:
    """Temporarily capture 224x224 raw attribution arrays in memory without artifact I/O."""
    sink: list[np.ndarray] = []
    token = _ACTIVE_RAW_MAP_SINK.set(sink)
    try:
        yield sink
    finally:
        _ACTIVE_RAW_MAP_SINK.reset(token)


from backend.ml.explainability.evaluation import evaluate_explanation_sanity  # noqa: E402


def _to_artifact_uri(path: Path, cfg: EngineConfig) -> str:
    """Return a non-sensitive relative artifact URI avoiding internal user directory paths."""
    try:
        rel = path.relative_to(PROJECT_ROOT)
        return f"local://{rel.as_posix()}"
    except ValueError:
        try:
            rel = path.relative_to(cfg.outputs_dir)
            return f"local://outputs/{rel.as_posix()}"
        except ValueError:
            return f"local://{path.name}"


def _dim_unobserved_region(
    overlay_rgb: np.ndarray,
    orig_rgb_float: np.ndarray,
    observed_mask: np.ndarray,
) -> np.ndarray:
    """Visibly mark unobserved pixels outside the classifier crop box without stretching heatmaps."""
    if bool(np.all(observed_mask)):
        return overlay_rgb

    out = overlay_rgb.copy()
    unobserved = ~observed_mask
    # Dimmed neutral grayscale outside observed classifier region
    out[unobserved] = np.clip(orig_rgb_float[unobserved] * 0.35 * 255.0, 0, 255).astype(np.uint8)

    # Draw a 1px dashed/solid bounding box around the observed classifier crop region
    ys, xs = np.where(observed_mask)
    if ys.size > 0 and xs.size > 0:
        cv2.rectangle(
            out,
            (int(xs.min()), int(ys.min())),
            (int(xs.max()), int(ys.max())),
            color=(255, 220, 80),
            thickness=1,
        )
    return out


def _match_image_to_map_size(image: Image.Image, target_h: int, target_w: int) -> Image.Image:
    """Resize PIL image before NumPy float conversions only if size differs from bounded target map."""
    if image.size == (target_w, target_h):
        return image
    return image.resize((target_w, target_h), Image.Resampling.BILINEAR)


def render_non_negative_overlays(
    original_image: Image.Image,
    aligned_map: np.ndarray,
    observed_mask: np.ndarray,
) -> tuple[Image.Image, Image.Image]:
    """Render non-negative CAM heatmap and overlay restricted strictly to observed_mask."""
    target_h, target_w = aligned_map.shape[:2]
    sized_img = _match_image_to_map_size(original_image, target_h, target_w)
    orig_rgb = np.asarray(sized_img.convert("RGB"), dtype=np.float32) / 255.0
    del sized_img

    obs_vals = np.where(observed_mask, np.nan_to_num(aligned_map, nan=0.0), 0.0)
    obs_vals = np.clip(obs_vals, 0.0, 1.0).astype(np.float32)

    heat_uint8 = (obs_vals * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    heat_rgb[~observed_mask] = 32
    heat_img = Image.fromarray(heat_rgb, mode="RGB")
    del heat_uint8, heat_bgr, heat_rgb

    overlay_rgb = show_cam_on_image(orig_rgb, obs_vals, use_rgb=True)
    del obs_vals
    overlay_rgb = _dim_unobserved_region(overlay_rgb, orig_rgb, observed_mask)
    overlay_img = Image.fromarray(overlay_rgb, mode="RGB")
    del overlay_rgb, orig_rgb
    return heat_img, overlay_img


def _iter_signed_diverging_overlays(
    original_image: Image.Image,
    aligned_signed_map: np.ndarray,
    observed_mask: np.ndarray,
    v_abs_max: float,
):
    """Yield (kind, Image) sequentially and drop temporary float32 buffers between overlays."""
    target_h, target_w = aligned_signed_map.shape[:2]
    sized_img = _match_image_to_map_size(original_image, target_h, target_w)
    orig_rgb = np.asarray(sized_img.convert("RGB"), dtype=np.float32) / 255.0
    del sized_img

    signed = np.where(observed_mask, np.nan_to_num(aligned_signed_map, nan=0.0), 0.0)
    scale = max(float(v_abs_max), 1e-8)
    pos_norm = np.clip(signed / scale, 0.0, 1.0)
    neg_norm = np.clip(-signed / scale, 0.0, 1.0)
    del signed

    warm_color = np.array([235.0, 64.0, 52.0], dtype=np.float32) / 255.0
    cool_color = np.array([36.0, 118.0, 224.0], dtype=np.float32) / 255.0

    # 1. Standalone diverging heatmap on neutral gray canvas
    heat_canvas = np.full_like(orig_rgb, 0.92)
    heat_canvas = heat_canvas * (1.0 - pos_norm[..., None]) + warm_color * pos_norm[..., None]
    heat_canvas = heat_canvas * (1.0 - neg_norm[..., None]) + cool_color * neg_norm[..., None]
    heat_rgb = np.clip(heat_canvas * 255.0, 0, 255).astype(np.uint8)
    del heat_canvas
    heat_rgb[~observed_mask] = 32
    heat_img = Image.fromarray(heat_rgb, mode="RGB")
    del heat_rgb
    yield "heatmap", heat_img

    def _blend(weight_pos: np.ndarray | None, weight_neg: np.ndarray | None) -> Image.Image:
        has_pos = weight_pos is not None
        has_neg = weight_neg is not None
        if has_pos and has_neg:
            mag = np.maximum(weight_pos, weight_neg)
        elif has_pos:
            mag = weight_pos
        else:
            assert weight_neg is not None
            mag = weight_neg
        alpha = np.clip(0.75 * mag, 0.0, 0.75)
        tint = np.zeros_like(orig_rgb)
        if has_pos:
            tint += warm_color * weight_pos[..., None]  # type: ignore[index]
        if has_neg:
            tint += cool_color * weight_neg[..., None]  # type: ignore[index]
        mag_3 = mag[..., None]
        tint = np.where(mag_3 > 1e-8, tint / np.maximum(mag_3, 1e-8), 0.0)
        blended = orig_rgb * (1.0 - alpha[..., None]) + tint * alpha[..., None]
        del alpha, mag_3, tint
        out_u8 = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
        del blended
        out_u8 = _dim_unobserved_region(out_u8, orig_rgb, observed_mask)
        img = Image.fromarray(out_u8, mode="RGB")
        del out_u8
        return img

    yield "combined", _blend(pos_norm, neg_norm)
    yield "positive", _blend(pos_norm, None)
    del pos_norm
    yield "negative", _blend(None, neg_norm)
    del neg_norm, orig_rgb


def render_signed_diverging_overlays(
    original_image: Image.Image,
    aligned_signed_map: np.ndarray,
    observed_mask: np.ndarray,
    v_abs_max: float,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    """Render symmetric diverging signed visualizations (warm=+, cool=-, neutral=0).

    Uses a shared symmetric scale `v_abs_max = max(|min|, |max|)` across positive, negative,
    and combined views so relative magnitudes remain directly comparable.
    Returns: (diverging_heatmap_img, combined_overlay_img, positive_overlay_img, negative_overlay_img).
    """
    rendered = dict(_iter_signed_diverging_overlays(original_image, aligned_signed_map, observed_mask, v_abs_max))
    return (
        rendered["heatmap"],
        rendered["combined"],
        rendered["positive"],
        rendered["negative"],
    )


def finalize_explanation(
    model_id: str,
    technique: XAITechnique,
    target_class_name: str,
    target_class_index: int,
    raw_map: np.ndarray,
    original_image: Image.Image,
    execution_time_ms: float,
    configuration: dict[str, Any],
    attribution_type: Literal["non_negative_activation", "signed_contribution"] = "non_negative_activation",
    spatial_transform: SpatialTransform | None = None,
    model_version: str | None = None,
    preprocessing_spec: PreprocessingSpec | None = None,
    surrogate_fidelity: dict[str, float] | None = None,
    scientific_limitations: list[str] | None = None,
    extra_raw_arrays: dict[str, np.ndarray] | None = None,
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    config: EngineConfig | None = None,
    raw_map_sink: list[np.ndarray] | None = None,
) -> ExplanationResult:
    """Validate, optionally render/save bounded visualization artifacts, and package metadata."""
    cfg = config or get_default_config()
    arr_224 = np.asarray(raw_map, dtype=np.float32)
    sanity = evaluate_explanation_sanity(arr_224)
    if not sanity["finite"]:
        raise ValueError("Attribution map contains non-finite values.")

    if raw_map_sink is not None:
        raw_map_sink.append(arr_224.copy())
    ctx_sink = _ACTIVE_RAW_MAP_SINK.get()
    if ctx_sink is not None:
        ctx_sink.append(arr_224.copy())

    transform = spatial_transform or compute_spatial_transform(
        normalized_width=original_image.width,
        normalized_height=original_image.height,
        spec=preprocessing_spec or PreprocessingSpec(),
    )

    heatmap_path: str | None = None
    overlay_path: str | None = None
    positive_map_path: str | None = None
    negative_map_path: str | None = None
    raw_artifact_path: str | None = None
    artifact_uri: str | None = None
    config_out = dict(configuration)
    if attribution_type == "signed_contribution":
        v_abs_max = float(np.max(np.abs(arr_224)))
        config_out["symmetric_scale_abs_max"] = round(v_abs_max, 6)
        config_out["visualization_semantics"] = (
            "Diverging symmetric scale [-v_abs_max, +v_abs_max]: warm=supports explained class, "
            "cool=opposes explained class, neutral=near zero."
        )
    else:
        v_abs_max = 0.0

    if save_artifacts:
        aligned_viz: np.ndarray | None = None
        obs_mask_viz: np.ndarray | None = None
        viz_img: Image.Image | None = None
        try:
            viz_w, viz_h, viz_downsampled = compute_bounded_dimensions(
                original_image.width,
                original_image.height,
                cfg.max_xai_visualization_edge,
            )
            viz_frame = (
                "bounded_normalized_image" if viz_downsampled else "normalized_original_image"
            )
            config_out["visualization_coordinate_frame"] = viz_frame
            config_out["visualization_dimensions"] = [viz_w, viz_h]
            config_out["original_dimensions"] = [original_image.width, original_image.height]
            config_out["downsampled_for_visualization"] = viz_downsampled
            config_out["max_xai_visualization_edge"] = cfg.max_xai_visualization_edge

            # Resize PIL image first when exceeding max edge; never allocate full-res float arrays
            viz_img = (
                original_image.resize((viz_w, viz_h), Image.Resampling.BILINEAR)
                if viz_downsampled
                else original_image
            )
            aligned_viz, obs_mask_viz = inverse_map_to_target_resolution(
                arr_224,
                transform=transform,
                target_width=viz_w,
                target_height=viz_h,
                interpolation="continuous",
            )

            out_dir = Path(cfg.outputs_dir) / "xai"
            out_dir.mkdir(parents=True, exist_ok=True)
            base_name = f"{artifact_prefix}_{model_id}_{technique.value}"

            p_heat = out_dir / f"{base_name}_heatmap.png"
            p_over = out_dir / f"{base_name}_overlay.png"
            p_raw = out_dir / f"{base_name}_raw.npz"

            if attribution_type == "signed_contribution":
                p_pos = out_dir / f"{base_name}_positive_overlay.png"
                p_neg = out_dir / f"{base_name}_negative_overlay.png"
                path_map = {
                    "heatmap": p_heat,
                    "combined": p_over,
                    "positive": p_pos,
                    "negative": p_neg,
                }
                for kind, img in _iter_signed_diverging_overlays(
                    original_image=viz_img,
                    aligned_signed_map=aligned_viz,
                    observed_mask=obs_mask_viz,
                    v_abs_max=v_abs_max,
                ):
                    img.save(path_map[kind])
                    del img
                positive_map_path = str(p_pos)
                negative_map_path = str(p_neg)
            else:
                heat_img, comb_img = render_non_negative_overlays(
                    original_image=viz_img,
                    aligned_map=aligned_viz,
                    observed_mask=obs_mask_viz,
                )
                heat_img.save(p_heat)
                comb_img.save(p_over)
                del heat_img, comb_img

            npz_payload: dict[str, np.ndarray] = {
                "raw_map_classifier_space": arr_224,
                "aligned_map_visualization_space": aligned_viz,
                "observed_mask_visualization_space": obs_mask_viz,
                "observed_mask": obs_mask_viz,
                "visualization_coordinate_frame": np.array([viz_frame]),
                "visualization_dimensions": np.array([viz_w, viz_h], dtype=np.int32),
                "original_dimensions": np.array(
                    [original_image.width, original_image.height], dtype=np.int32
                ),
                "downsampled_for_visualization": np.array([viz_downsampled], dtype=bool),
            }
            if not viz_downsampled:
                npz_payload["aligned_map_original_space"] = aligned_viz
            if extra_raw_arrays:
                for k, v in extra_raw_arrays.items():
                    npz_payload[k] = np.asarray(v)
            np.savez_compressed(p_raw, **npz_payload)
            del npz_payload

            heatmap_path = str(p_heat)
            overlay_path = str(p_over)
            raw_artifact_path = str(p_raw)
            artifact_uri = _to_artifact_uri(p_over, cfg)
        except OSError as exc:
            config_out["artifact_save_error"] = sanitize_error_message(exc, "xai_artifact_save")
        finally:
            aligned_viz = None
            obs_mask_viz = None
            viz_img = None

    return ExplanationResult(
        model_id=model_id,
        technique=technique,
        status="success",
        explained_target_class=target_class_name,
        target_class_index=target_class_index,
        model_version=model_version,
        preprocessing_provenance=(preprocessing_spec.provenance if preprocessing_spec else "provisional"),
        attribution_type=attribution_type,
        heatmap_shape=(int(arr_224.shape[0]), int(arr_224.shape[1])),
        min_score=round(float(np.min(arr_224)), 6),
        max_score=round(float(np.max(arr_224)), 6),
        mean_abs_score=round(float(np.mean(np.abs(arr_224))), 6),
        execution_time_ms=round(execution_time_ms, 2),
        heatmap_path=heatmap_path,
        overlay_path=overlay_path,
        positive_map_path=positive_map_path,
        negative_map_path=negative_map_path,
        raw_artifact_path=raw_artifact_path,
        artifact_uri=artifact_uri,
        geometry=transform,
        observed_region_coverage=transform.observed_area_fraction,
        surrogate_fidelity=surrogate_fidelity,
        quality_metrics=sanity,
        configuration=config_out,
        scientific_limitations=scientific_limitations or [],
    )


def run_cam_explanation(
    cam_cls: type,
    technique: XAITechnique,
    entry: LoadedModelEntry,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_index: int = 1,
    spatial_transform: SpatialTransform | None = None,
    preprocessing_spec: PreprocessingSpec | None = None,
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    config: EngineConfig | None = None,
    raw_map_sink: list[np.ndarray] | None = None,
) -> ExplanationResult:
    """Execute gradient-based CAM under execution lock with hook cleanup and finite checks."""
    cfg = config or get_default_config()
    if target_class_index not in (0, 1):
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=technique,
            status="failed",
            explained_target_class="INVALID",
            target_class_index=target_class_index,
            error=f"Invalid target_class_index={target_class_index}; expected 0 or 1.",
        )

    target_class_name = entry.metadata.class_names[target_class_index]
    t0 = time.perf_counter()
    serial_ctx = _GLOBAL_XAI_LOCK if cfg.xai_serialized_execution else nullcontext()

    try:
        with serial_ctx:
            with entry.exec_lock:
                entry.model.eval()
                tensor = input_tensor.to(entry.device).detach().clone().requires_grad_(True)
                targets = [ClassifierOutputTarget(target_class_index)]

                with torch.enable_grad():
                    with cam_cls(model=entry.model, target_layers=entry.target_layers) as cam:
                        grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
                entry.model.zero_grad(set_to_none=True)
                del cam, tensor, targets

        raw_map = np.asarray(grayscale_cam, dtype=np.float32)
        if not np.isfinite(raw_map).all():
            raise ValueError("CAM produced non-finite attribution values.")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        target_layer_names = [type(layer).__name__ for layer in entry.target_layers]
        limitations = [
            "Non-negative CAM activation highlights regions contributing positively at coarse feature-map resolution upsampled to input dimensions.",
            "Grad-CAM/Grad-CAM++ intensity is not a disease probability and not a confirmed lesion boundary.",
        ]
        if float(np.max(raw_map)) <= 1e-8:
            limitations.append("CAM produced a near-zero activation map for this target class and input.")

        return finalize_explanation(
            model_id=entry.registration.model_id,
            technique=technique,
            target_class_name=target_class_name,
            target_class_index=target_class_index,
            raw_map=raw_map,
            original_image=original_image,
            execution_time_ms=elapsed_ms,
            configuration={
                "cam_class": cam_cls.__name__,
                "target_layers": target_layer_names,
                "device": entry.device.type,
                "serialized": cfg.xai_serialized_execution,
            },
            attribution_type="non_negative_activation",
            spatial_transform=spatial_transform,
            model_version=entry.registration.model_version,
            preprocessing_spec=preprocessing_spec or entry.registration.preprocessing,
            scientific_limitations=limitations,
            save_artifacts=save_artifacts,
            artifact_prefix=artifact_prefix,
            config=cfg,
            raw_map_sink=raw_map_sink,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExplanationResult(
            model_id=entry.registration.model_id,
            technique=technique,
            status="failed",
            explained_target_class=target_class_name,
            target_class_index=target_class_index,
            execution_time_ms=round(elapsed_ms, 2),
            error=sanitize_error_message(exc, f"xai_{technique.value}"),
        )
