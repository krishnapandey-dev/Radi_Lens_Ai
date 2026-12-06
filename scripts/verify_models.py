"""Verify all four RadiLens V2 checkpoints, architectures, and synthetic forward passes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.registry import ModelRegistry


def main() -> int:
    registry = ModelRegistry()
    summary: dict[str, dict] = {}
    all_ok = True

    synthetic_input = torch.randn(1, 3, 224, 224)

    for model_id in registry.supported_models:
        try:
            entry = registry.get_model(model_id)
            with torch.inference_mode():
                logits = entry.model(synthetic_input.to(entry.device))
                probs = torch.softmax(logits, dim=1)[0].cpu()

            prob_sum = float(probs.sum().item())
            valid_probs = (
                logits.shape == (1, 2)
                and torch.isfinite(logits).all().item()
                and torch.isfinite(probs).all().item()
                and abs(prob_sum - 1.0) < 1e-5
            )
            if not valid_probs:
                all_ok = False

            summary[model_id] = {
                "status": "VERIFIED" if valid_probs else "FAILED",
                "metadata": entry.metadata.model_dump(),
                "synthetic_logits_shape": list(logits.shape),
                "synthetic_probabilities": [round(float(x), 6) for x in probs.tolist()],
                "probability_sum": round(prob_sum, 6),
                "target_layers": [type(l).__name__ for l in entry.target_layers],
            }
        except Exception as exc:
            all_ok = False
            summary[model_id] = {"status": "FAILED", "error": str(exc)}
        finally:
            registry.unload_model(model_id)

    print(json.dumps(summary, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
