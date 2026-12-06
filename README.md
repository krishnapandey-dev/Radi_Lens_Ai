# RadiLens V2 — Explainable Pneumonia Detection Inference Engine

> Research-stage clinical decision-support system for chest X-ray pneumonia analysis. Not for autonomous clinical diagnosis.

## Project Structure

- `frontend/` — Approved static three-page UI (`index.html`, `patient-records.html`, `analytics.html`)
- `models/` — Trained PyTorch checkpoints (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`, gitignored)
- `backend/` — Hardened, spatially aligned ML inference engine (`validation`, `suitability`, `segmentation`, `geometry`, `preprocessing`, `classification`, `explainability`, `severity`, `pipeline`, `security`)
- `scripts/` — Verification (`verify_models.py`), CLI inference (`run_inference.py`), benchmarking (`benchmark.py`), and public-sample evaluation (`evaluate_public_sample.py`)
- `tests/` — Automated `pytest` verification, Phase 1.1 hardening, and Phase 1.2 scientific/XAI suite
- `docs/` — Technical backlog, model inventory, pipeline architecture, benchmarks, `PHASE_1_REPORT.md`, `PHASE_1_1_AUDIT_REPORT.md`, and `PHASE_1_2_SCIENTIFIC_REPORT.md`

## Quick Start (Phase 1.2)

```bash
# 1. Activate Python 3.11 virtual environment
source .venv/bin/activate

# 2. Verify dependency consistency and all four checkpoints
python -m pip check
python scripts/verify_models.py

# 3. Run full test & scientific verification suite (62 tests)
pytest -v tests/

# 4. Run CLI inference on a chest X-ray image (JPEG/PNG)
#    Note: UNCERTAIN inputs are blocked unless --allow-uncertain is passed for controlled research evaluation.
python scripts/run_inference.py \
  --image path/to/xray.png \
  --mode detailed \
  --primary-model resnet18 \
  --xai gradcam lime
```

See [docs/PHASE_1_2_SCIENTIFIC_REPORT.md](docs/PHASE_1_2_SCIENTIFIC_REPORT.md) for geometric spatial alignment, signed LIME/SHAP attribution details, real public chest X-ray evaluation, and [docs/TECHNICAL_BACKLOG.md](docs/TECHNICAL_BACKLOG.md) for open Phase 1.1 infrastructure items.
