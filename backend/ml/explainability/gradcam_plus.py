"""Grad-CAM++ explanation module for all four RadiLens V2 classifiers."""

from __future__ import annotations

import torch
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus

from backend.config import EngineConfig
from backend.ml.explainability import run_cam_explanation
from backend.ml.registry import LoadedModelEntry
from backend.schemas import ExplanationResult, XAITechnique


def explain_gradcam_plus(
    entry: LoadedModelEntry,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_index: int = 1,
    save_artifacts: bool = True,
    artifact_prefix: str = "xai",
    config: EngineConfig | None = None,
) -> ExplanationResult:
    """Generate a Grad-CAM++ attribution heatmap using verified target layers."""
    return run_cam_explanation(
        cam_cls=GradCAMPlusPlus,
        technique=XAITechnique.GRADCAM_PLUS,
        entry=entry,
        input_tensor=input_tensor,
        original_image=original_image,
        target_class_index=target_class_index,
        save_artifacts=save_artifacts,
        artifact_prefix=artifact_prefix,
        config=config,
    )
