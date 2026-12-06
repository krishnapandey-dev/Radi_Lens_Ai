"""Tests for checkpoint inspection, strict loading, registry caching, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from backend.config import EngineConfig
from backend.ml.checkpoint_loader import CheckpointLoadError, inspect_checkpoint
from backend.ml.registry import DEFAULT_REGISTRATIONS, ModelRegistry


EXPECTED_THRESHOLDS = {
    "resnet18": (0.50, "provisional_default"),
    "densenet121": (0.40, "checkpoint_metadata"),
    "vgg16": (0.50, "provisional_default"),
    "davit_tiny": (0.50, "checkpoint_metadata"),
}


@pytest.mark.parametrize("model_id", ["resnet18", "densenet121", "vgg16", "davit_tiny"])
def test_checkpoint_loads_strictly_and_passes_forward(
    shared_registry: ModelRegistry,
    model_id: str,
) -> None:
    entry = shared_registry.get_model(model_id)
    assert entry.metadata.weights_only_loaded is True
    assert entry.metadata.all_tensors_finite is True
    assert entry.metadata.class_names == ["NORMAL", "PNEUMONIA"]
    assert entry.metadata.class_to_index == {"NORMAL": 0, "PNEUMONIA": 1}

    exp_thr, exp_src = EXPECTED_THRESHOLDS[model_id]
    assert entry.metadata.threshold == pytest.approx(exp_thr)
    assert entry.metadata.threshold_source == exp_src

    assert entry.model.training is False
    assert len(entry.target_layers) >= 1

    # Single-instance caching: repeated get_model returns identical Python object
    entry_again = shared_registry.get_model(model_id)
    assert entry_again.model is entry.model

    # CPU forward pass validity
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        logits = entry.model(x)
        probs = torch.softmax(logits, dim=1)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
    assert float(probs.sum().item()) == pytest.approx(1.0, abs=1e-5)


def test_missing_checkpoint_raises_explicit_error(tmp_path: Path) -> None:
    cfg = EngineConfig(models_dir=tmp_path, outputs_dir=tmp_path / "out")
    reg = ModelRegistry(config=cfg)
    with pytest.raises(CheckpointLoadError, match="not exist|not found"):
        reg.get_model("resnet18")


def test_incompatible_state_dict_rejected_strictly(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / DEFAULT_REGISTRATIONS["resnet18"].checkpoint_filename
    torch.save({"model_state_dict": {"unexpected.weight": torch.ones(2, 2)}}, bad_ckpt)
    cfg = EngineConfig(models_dir=tmp_path, outputs_dir=tmp_path / "out")
    reg = ModelRegistry(config=cfg, verify_checksum=False)
    with pytest.raises(CheckpointLoadError, match="Strict state_dict loading failed"):
        reg.get_model("resnet18")


def test_non_finite_checkpoint_tensor_rejected(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "nan_ckpt.pth"
    torch.save({"state_dict": {"w": torch.tensor([1.0, float("nan")])}}, ckpt_path)
    with pytest.raises(CheckpointLoadError, match="Non-finite"):
        inspect_checkpoint("resnet18", ckpt_path)


def test_optional_mps_smoke_or_cpu_fallback(shared_config: EngineConfig) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("Apple MPS not available on this host")
    mps_reg = ModelRegistry(config=EngineConfig(
        models_dir=shared_config.models_dir,
        outputs_dir=shared_config.outputs_dir,
        device_preference="mps",
        cache_models=False,
    ))
    entry = mps_reg.get_model("resnet18")
    x = torch.randn(1, 3, 224, 224, device=entry.device)
    with torch.inference_mode():
        out = entry.model(x)
    assert out.shape == (1, 2)
    assert torch.isfinite(out).all()
