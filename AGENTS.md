# RadiLens V2 — Agent & Engineering Guidelines

## Scope & Guardrails

- **Frontend (`frontend/`)**: Approved final V2 static HTML UI (`index.html`, `patient-records.html`, `analytics.html`). Do not alter unless explicitly requested.
- **Checkpoints (`models/`)**: Never modify, retrain, quantize, or commit `.pth` checkpoints. Always load via `weights_only=True` and verify SHA-256 checksums.
- **Git**: Preserve `v1-backup`. Never commit `models/`, `.venv/`, `outputs/`, `.env`, or private datasets. Never force-push or run destructive clean/reset commands.
- **Clinical Safety**: RadiLens V2 is a research-stage decision-support engine. Never equate softmax confidence with clinical certainty, never treat XAI heatmaps as confirmed lesion boundaries, and never fabricate clinical accuracy or unverified RALE severity scores.
- **Suitability & Gating**: `REJECTED` and default `UNCERTAIN` inputs must never proceed to ordinary diagnostic inference. Untrusted requests must never bypass server-side suitability or resource limits.

## Standing Repository Workflow

After each successfully completed RadiLens development phase, execute the relevant tests, generate the implementation report, inspect staged changes for secrets and excluded assets, commit the verified implementation, automatically push to `origin/main`, and verify remote synchronization.

- **Testing & Scope Discipline**: Prefer minimal reliable fixes, targeted regression tests, and benchmarks only when necessary. Reserve full-system testing for integration milestones.

## Local Environment

```bash
source .venv/bin/activate
python scripts/verify_models.py
pytest -v tests/
```
