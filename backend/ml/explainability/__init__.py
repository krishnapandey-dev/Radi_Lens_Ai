"""Explainable AI utilities shared across Grad-CAM, Grad-CAM++, LIME, and SHAP."""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from backend.config import EngineConfig, get_default_config
from backend.ml.registry import LoadedModelEntry
from backend.ml.security import sanitize_error_message
from backend.schemas import ExplanationResult, XAITechnique


_GLOBAL_XAI_LOCK = RLock()


def normalize_attribution_for_overlay(attribution_map: np.ndarray) -> np.ndarray:
    """Convert a 2D attribution map (unsigned or signed) to [0, 1] float32 intensity."""
    arr = np.asarray(attribution_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D attribution map, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Attribution map contains non-finite values.")

    if arr.min() < 0.0:
        mag = np.abs(arr)
    else:
        mag = arr - arr.min()

    max_val = float(mag.max())
    if max_val > 1e-8:
        mag = mag / max_val
    return np.clip(mag, 0.0, 1.0).astype(np.float32)


def build_aligned_overlay(
    original_image: Image.Image,
    normalized_heatmap_224: np.ndarray,
) -> tuple[Image.Image, Image.Image]:
    """Resize a 224x224 [0, 1] heatmap to original image dimensions and blend an RGB overlay."""
    orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.float32) / 255.0
    orig_h, orig_w = orig_rgb.shape[:2]

    resized_heat = cv2.resize(
        normalized_heatmap_224,
        (orig_w, orig_h),
        interpolation=cv2.INTER_LINEAR,
    )
    resized_heat = np.clip(resized_heat, 0.0, 1.0).astype(np.float32)

    heatmap_uint8 = (resized_heat * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay_rgb = show_cam_on_image(orig_rgb, resized_heat, use_rgb=True)
    return Image.fromarray(heatmap_rgb, mode="RGB"), Image.fromarray(overlay_rgb, mode="RGB")


def finalize_explanation(
    model_id: str,
    technique: XAITechnique,
    target_class_name: str,
    target_class_index: int,
    raw_map: np.ndarray,
    original_image: Image.Image,
    execution_time_ms: float,
    configuration: dict[str, Any],
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    config: EngineConfig | None = None,
) -> ExplanationResult:
    """Validate, align, optionally persist, and package an XAI attribution map."""
    cfg = config or get_default_config()
    norm_heat = normalize_attribution_for_overlay(raw_map)

    heatmap_path: str | None = None
    overlay_path: str | None = None
    config_out = dict(configuration)
    if save_artifacts:
        try:
            heatmap_img, overlay_img = build_aligned_overlay(original_image, norm_heat)
            out_dir = Path(cfg.outputs_dir) / "xai"
            out_dir.mkdir(parents=True, exist_ok=True)
            p_heat = out_dir / f"{artifact_prefix}_{model_id}_{technique.value}_heatmap.png"
            p_over = out_dir / f"{artifact_prefix}_{model_id}_{technique.value}_overlay.png"
            heatmap_img.save(p_heat)
            overlay_img.save(p_over)
            heatmap_path = str(p_heat)
            overlay_path = str(p_over)
        except OSError as exc:
            config_out["artifact_save_error"] = sanitize_error_message(exc, "xai_artifact_save")

    return ExplanationResult(
        model_id=model_id,
        technique=technique,
        status="success",
        explained_target_class=target_class_name,
        target_class_index=target_class_index,
        heatmap_shape=(int(raw_map.shape[0]), int(raw_map.shape[1])),
        min_score=round(float(np.min(raw_map)), 6),
        max_score=round(float(np.max(raw_map)), 6),
        mean_abs_score=round(float(np.mean(np.abs(raw_map))), 6),
        execution_time_ms=round(execution_time_ms, 2),
        heatmap_path=heatmap_path,
        overlay_path=overlay_path,
        configuration=config_out,
    )


def run_cam_explanation(
    cam_cls: type,
    technique: XAITechnique,
    entry: LoadedModelEntry,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_index: int = 1,
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    config: EngineConfig | None = None,
) -> ExplanationResult:
    """Execute gradient-based CAM under model execution lock so shared hooks cannot collide."""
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

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        target_layer_names = [type(layer).__name__ for layer in entry.target_layers]
        return finalize_explanation(
            model_id=entry.registration.model_id,
            technique=technique,
            target_class_name=target_class_name,
            target_class_index=target_class_index,
            raw_map=np.asarray(grayscale_cam, dtype=np.float32),
            original_image=original_image,
            execution_time_ms=elapsed_ms,
            configuration={
                "cam_class": cam_cls.__name__,
                "target_layers": target_layer_names,
                "device": entry.device.type,
                "serialized": cfg.xai_serialized_execution,
            },
            save_artifacts=save_artifacts,
            artifact_prefix=artifact_prefix,
            config=cfg,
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
