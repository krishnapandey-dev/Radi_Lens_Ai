# RadiLens V2 — Explainable Pneumonia Detection Inference Engine

> Research-stage clinical decision-support system for chest X-ray pneumonia analysis. Not for autonomous clinical diagnosis.

## Deployment

- **Web application:** [RadiLens](https://radi-lens-ai.pages.dev)
- **Render backend API:** [radilens-backend.onrender.com](https://radilens-backend.onrender.com)
- **Inference:** private Google Cloud Run CPU service, built from `Dockerfile.inference` and served by `backend/inference_service.py`. Render selects `remote_http`; the service URL is configured privately in `RADILENS_INFERENCE_URL`.
- **Authentication / database:** Supabase Auth and PostgreSQL.
- **Artifact storage:** private Cloudflare R2.

Browser → Cloudflare Pages → Render FastAPI → Google Cloud Run (HTTPX, application bearer token and configured Google IAM ID token). The browser never calls the inference service directly. Hugging Face Spaces and Oracle VM deployment are legacy alternatives, not the current production topology. See [deployment checklist](deploy/DEPLOYMENT_CHECKLIST.md) for configuration and verification. Live Cloud Run operation was reported by the project owner on 10 December 2026; the exact service URL, region and resource settings are not recorded in Git.

## Project Structure

- `frontend-next/` — Current React/TypeScript/Vite application deployed to Cloudflare Pages
- `frontend/` — Legacy approved static three-page UI (`index.html`, `patient-records.html`, `analytics.html`)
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

# 3. Run full test & scientific verification suite (historical Phase 1.2: 62 tests; current count may differ)
pytest -v tests/

# 4. Run CLI inference on a chest X-ray image (JPEG/PNG)
#    Review the exact frontal chest radiograph first; research-only confirmation is required.
python scripts/run_inference.py \
  --image path/to/xray.png \
  --mode detailed \
  --primary-model resnet18 \
  --xai gradcam lime --confirm-reviewed-frontal
```

See [docs/PHASE_1_2_SCIENTIFIC_REPORT.md](docs/PHASE_1_2_SCIENTIFIC_REPORT.md) for geometric spatial alignment, signed LIME/SHAP attribution details, real public chest X-ray evaluation, and [docs/TECHNICAL_BACKLOG.md](docs/TECHNICAL_BACKLOG.md) for open Phase 1.1 infrastructure items.


### Controlled research inference

Review the exact image first and confirm it is a frontal chest radiograph. Then run locally:

```bash
python scripts/run_inference.py --image /path/to/reviewed.png --mode quick --xai gradcam --confirm-reviewed-frontal
```

For an already reviewed public frontal cohort, use `python scripts/evaluate_public_sample.py --confirm-reviewed-frontal-cohort`. Requested segmentation and attribution proxies must succeed; Quick mode cannot request a proxy. No automatic radiograph identity or clinical diagnosis is claimed. The Python pipeline's `trusted_reviewed_input` argument is reserved for trusted operator/server code; it must not be copied from untrusted request JSON. The legacy automatic view acceptance setting has no effect.
