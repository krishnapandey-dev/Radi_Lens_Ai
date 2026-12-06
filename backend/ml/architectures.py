"""Model architecture builders, target-layer mapping, and device selection."""

from __future__ import annotations

from typing import Callable

import timm
import torch
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 2) -> nn.Module:
    """Build torchvision ResNet18 for binary chest X-ray classification."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_densenet121(num_classes: int = 2) -> nn.Module:
    """Build torchvision DenseNet121 for binary chest X-ray classification."""
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def build_vgg16(num_classes: int = 2) -> nn.Module:
    """Build torchvision VGG16 (non-BN) for binary chest X-ray classification."""
    model = models.vgg16(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def build_davit_tiny(
    num_classes: int = 2,
    timm_model_name: str = "davit_tiny.msft_in1k",
) -> nn.Module:
    """Build timm DaViT-Tiny without downloading pretrained ImageNet weights."""
    return timm.create_model(timm_model_name, pretrained=False, num_classes=num_classes)


ARCHITECTURE_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "resnet18": build_resnet18,
    "densenet121": build_densenet121,
    "vgg16": build_vgg16,
    "davit_tiny": build_davit_tiny,
}


def get_xai_target_layers(model_id: str, model: nn.Module) -> list[nn.Module]:
    """Return architecture-verified spatial target layers (NCHW feature maps) for CAM methods."""
    if model_id == "resnet18":
        return [model.layer4[-1]]
    if model_id == "densenet121":
        # DenseNet121 applies F.relu functionally after features.norm5 in forward().
        return [model.features.norm5]
    if model_id == "vgg16":
        # features[29] is the ReLU after the final Conv2d (14x14 spatial map).
        return [model.features[29]]
    if model_id == "davit_tiny":
        # Verified in timm 1.0.31: stages[-1] outputs (B, 768, 7, 7) in NCHW layout.
        return [model.stages[-1]]
    raise ValueError(f"Unsupported model_id for target layer resolution: {model_id}")


def resolve_device(preference: str = "cpu") -> torch.device:
    """Resolve torch.device with CPU as mandatory baseline and optional MPS/CUDA."""
    pref = (preference or "cpu").strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device("cpu")
