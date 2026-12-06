"""Safe PyTorch checkpoint inspection, strict loading, and model parameter auditing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from backend.schemas import CheckpointMetadata


class CheckpointLoadError(RuntimeError):
    """Raised when a checkpoint is missing, malformed, non-finite, or incompatible."""


def compute_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _extract_state_dict(raw_obj: Any) -> tuple[dict[str, torch.Tensor], str]:
    """Extract state_dict from model_state_dict, state_dict, or direct tensor dict."""
    if not isinstance(raw_obj, dict):
        raise CheckpointLoadError(f"Expected checkpoint dict, got {type(raw_obj).__name__}.")

    if "model_state_dict" in raw_obj and isinstance(raw_obj["model_state_dict"], dict):
        return raw_obj["model_state_dict"], "model_state_dict"
    if "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], dict):
        return raw_obj["state_dict"], "state_dict"
    if raw_obj and all(isinstance(v, torch.Tensor) for v in raw_obj.values()):
        return raw_obj, "direct_state_dict"
    raise CheckpointLoadError(
        "Checkpoint does not contain 'model_state_dict', 'state_dict', or a direct tensor dictionary."
    )


def _validate_tensor_dict(state_dict: dict[str, torch.Tensor]) -> tuple[list[str], int, bool]:
    """Check floating-point tensors are finite and count state_dict tensor elements."""
    dtypes: set[str] = set()
    total_elements = 0
    for key, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            raise CheckpointLoadError(f"Non-tensor entry in state_dict for key '{key}'.")
        dtypes.add(str(tensor.dtype))
        total_elements += int(tensor.numel())
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise CheckpointLoadError(f"Non-finite values detected in checkpoint tensor '{key}'.")
    return sorted(dtypes), total_elements, True


def count_model_parameters(model: nn.Module) -> tuple[int, int, int]:
    """Return (total_parameters, trainable_parameters, registered_buffer_elements) from nn.Module."""
    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    buffer_elements = sum(int(b.numel()) for b in model.buffers())
    return total_params, trainable_params, buffer_elements


def load_checkpoint_raw(path: Path) -> tuple[Any, bool]:
    """Load checkpoint safely onto CPU with weights_only=True."""
    if not path.is_file():
        raise CheckpointLoadError(f"Checkpoint file not found: {path}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        return obj, True
    except Exception as exc:
        raise CheckpointLoadError(f"Safe weights_only=True load failed for {path}: {exc}") from exc


def inspect_checkpoint(
    model_id: str,
    path: Path,
    default_threshold: float = 0.5,
    expected_sha256: str | None = None,
    instantiated_model: nn.Module | None = None,
) -> tuple[CheckpointMetadata, dict[str, torch.Tensor]]:
    """Inspect a checkpoint, verify optional checksum, and return metadata + validated state_dict."""
    if not path.is_file():
        raise CheckpointLoadError(f"Checkpoint file does not exist: {path}")

    sha256 = compute_sha256(path)
    if expected_sha256 and sha256 != expected_sha256:
        raise CheckpointLoadError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {sha256}."
        )

    raw_obj, weights_only_loaded = load_checkpoint_raw(path)
    state_dict, sd_format = _extract_state_dict(raw_obj)
    dtypes, sd_elements, all_finite = _validate_tensor_dict(state_dict)

    raw_classes = raw_obj.get("class_names")
    if isinstance(raw_classes, (list, tuple)) and len(raw_classes) == 2:
        class_names = [str(c) for c in raw_classes]
    else:
        class_names = ["NORMAL", "PNEUMONIA"]
    class_to_index = {name: idx for idx, name in enumerate(class_names)}

    raw_thresh = raw_obj.get("threshold")
    if raw_thresh is not None:
        threshold = float(raw_thresh)
        threshold_source = "checkpoint_metadata"
    else:
        threshold = float(default_threshold)
        threshold_source = "provisional_default"

    raw_img_size = raw_obj.get("image_size")
    input_size = int(raw_img_size) if raw_img_size is not None else None

    if instantiated_model is not None:
        total_params, trainable_params, buffer_elements = count_model_parameters(instantiated_model)
    else:
        # Fallback estimate excluding tracked integer counters when no model is passed
        total_params = sd_elements
        trainable_params = None
        buffer_elements = None

    metadata = CheckpointMetadata(
        model_id=model_id,
        checkpoint_path=str(path),
        file_size_bytes=path.stat().st_size,
        sha256=sha256,
        weights_only_loaded=weights_only_loaded,
        state_dict_format=sd_format,
        architecture_label=raw_obj.get("architecture"),
        timm_model_name=raw_obj.get("model_name"),
        class_names=class_names,
        class_to_index=class_to_index,
        input_size=input_size,
        threshold=threshold,
        threshold_source=threshold_source,  # type: ignore[arg-type]
        epoch=int(raw_obj["epoch"]) if raw_obj.get("epoch") is not None else None,
        val_loss=float(raw_obj["val_loss"]) if raw_obj.get("val_loss") is not None else None,
        val_accuracy=float(raw_obj["val_accuracy"]) if raw_obj.get("val_accuracy") is not None else None,
        batch_size=int(raw_obj["batch_size"]) if raw_obj.get("batch_size") is not None else None,
        learning_rate=float(raw_obj["learning_rate"]) if raw_obj.get("learning_rate") is not None else None,
        weight_dtypes=dtypes,
        parameter_count=total_params,
        trainable_parameter_count=trainable_params,
        registered_buffer_elements=buffer_elements,
        state_dict_tensor_elements=sd_elements,
        tensor_count=len(state_dict),
        all_tensors_finite=all_finite,
    )
    return metadata, state_dict


def load_strict_model(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[nn.Module, torch.device]:
    """Load state_dict strictly in eval mode, verify parameter finiteness, and move to device."""
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise CheckpointLoadError(f"Strict state_dict loading failed: {exc}") from exc

    model.eval()
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise CheckpointLoadError(f"Loaded parameter '{name}' contains non-finite values.")

    if device.type != "cpu":
        try:
            model = model.to(device)
            return model, device
        except Exception:
            model = model.to(torch.device("cpu"))
            return model, torch.device("cpu")

    return model, torch.device("cpu")
