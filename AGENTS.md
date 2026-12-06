# RadiLens V2 — Agent & Engineering Guidelines

## Scope & Guardrails

- **Frontend (`frontend/`)**: Approved final V2 static HTML UI (`index.html`, `patient-records.html`, `analytics.html`). Do not alter unless explicitly requested.
- **Checkpoints (`models/`)**: Never modify, retrain, quantize, or commit `.pth` checkpoints. Always load via `weights_only=True` and verify SHA-256 checksums.
- **Git**: Preserve `v1-backup`. Never commit `models/`, `.venv/`, `outputs/`, `.env`, or private datasets. Never force-push or run destructive clean/reset commands.
- **Clinical Safety**: RadiLens V2 is a research-stage decision-support engine. Never equate softmax confidence with clinical certainty, never treat XAI heatmaps as confirmed lesion boundaries, and never fabricate clinical accuracy or unverified RALE severity scores.

## Local Environment

```bash
source .venv/bin/activate
python scripts/verify_models.py
pytest -v tests/
```
