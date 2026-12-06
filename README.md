# RadiLens V2 — Explainable Pneumonia Detection Inference Engine

> Research-stage clinical decision-support system for chest X-ray pneumonia analysis. Not for autonomous clinical diagnosis.

## Project Structure

- `frontend/` — Approved static three-page UI (`index.html`, `patient-records.html`, `analytics.html`)
- `models/` — Trained PyTorch checkpoints (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`, gitignored)
- `backend/` — Modular ML inference engine (`validation`, `segmentation`, `preprocessing`, `classification`, `explainability`, `severity`, `pipeline`)
- `scripts/` — Verification (`verify_models.py`), CLI inference (`run_inference.py`), and benchmarking (`benchmark.py`)
- `tests/` — Automated `pytest` verification suite
- `docs/` — Architecture, model inventory, benchmarks, and `PHASE_1_REPORT.md`

## Quick Start (Phase 1 Local Inference)

```bash
# 1. Activate Python 3.11 virtual environment
source .venv/bin/activate

# 2. Verify all four checkpoints & synthetic forward passes
python scripts/verify_models.py

# 3. Run unit & integration tests (37 tests)
pytest -v tests/

# 4. Run CLI inference on a chest X-ray image (JPEG/PNG)
python scripts/run_inference.py \
  --image path/to/xray.png \
  --mode quick \
  --primary-model resnet18 \
  --xai gradcam
```

See [docs/PHASE_1_REPORT.md](docs/PHASE_1_REPORT.md) for verified model metadata, 4×4 XAI compatibility, and CPU/RAM benchmarks.
