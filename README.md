# RadiLens V2 — Explainable Pneumonia Detection Inference Engine

> Research-stage clinical decision-support system for chest X-ray pneumonia analysis. Not for autonomous clinical diagnosis.

## Project Structure

- `frontend/` — Approved static three-page UI (`index.html`, `patient-records.html`, `analytics.html`)
- `models/` — Trained PyTorch checkpoints (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`, gitignored)
- `backend/` — Hardened ML inference engine (`validation`, `suitability`, `segmentation`, `preprocessing`, `classification`, `explainability`, `severity`, `pipeline`, `security`)
- `scripts/` — Verification (`verify_models.py`), CLI inference (`run_inference.py`), and benchmarking (`benchmark.py`)
- `tests/` — Automated `pytest` verification and Phase 1.1 hardening regression suite
- `docs/` — Architecture, model inventory, benchmarks, `PHASE_1_REPORT.md`, and `PHASE_1_1_AUDIT_REPORT.md`

## Quick Start (Phase 1.1 Hardened Engine)

```bash
# 1. Activate Python 3.11 virtual environment
source .venv/bin/activate

# 2. Verify all four checkpoints & synthetic forward passes
python scripts/verify_models.py

# 3. Run full test & hardening regression suite (52 tests)
pytest -v tests/

# 4. Run CLI inference on a chest X-ray image (JPEG/PNG)
#    Note: UNCERTAIN inputs are blocked unless --allow-uncertain is explicitly passed for research testing.
python scripts/run_inference.py \
  --image path/to/xray.png \
  --mode quick \
  --primary-model resnet18 \
  --xai gradcam
```

See [docs/PHASE_1_1_AUDIT_REPORT.md](docs/PHASE_1_1_AUDIT_REPORT.md) for Phase 1.1 hardening results, resource limits, suitability gating, and cached vs uncached benchmarks.
