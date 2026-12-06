# RadiLens V2 — Phase 1.1 Core Inference Engine Hardening Audit Report

## 1. Baseline Commit and Environment

- **Repository**: `https://github.com/krishnapandey-dev/Radi_Lens_Ai`
- **Baseline Commit (`main` / `origin/main`)**: `ab99d99f5fd495ed4f0d78ccc1aa77d3f3229bb8`
- **Legacy Backup Branch (`origin/v1-backup`)**: `325c90e274b7f16a24c67040ec7450cb3909e5a4` (preserved untouched)
- **Host & OS**: MacBook Air (`macOS-26.7.1-arm64-arm-64bit`, Apple M1, 8 logical cores, 8.0 GiB RAM)
- **Python Environment**: `.venv` (Python `3.11.15`, PyTorch `2.15.0`, CPU baseline)

## 2. Baseline Verification Results

Executed prior to Phase 1.1 edits:
- `git status --short --branch`: `## main...origin/main` (clean)
- `git ls-files models/`: empty (all 4 checkpoints ignored and untracked)
- `python -m pip check`: `No broken requirements found.`
- `python -m pytest -v tests/`: **`37 passed, 7 warnings in 39.77s`**
- Baseline model SHA-256 checksums:
  - `resnet18_pneumonia_full_dataset.pth`: `1b219c5edff84478f63c49563b8bd83b181d510c770aa5c1ba005c6f3bd2b94a`
  - `densenet121_pneumonia_full_dataset.pth`: `a878b90ea93b6d413655798bd94b6b43e5bbee3cc99eef6fe04602560239d3c9`
  - `vgg16_pneumonia_full_dataset.pth`: `7872ed4b35adf718ce7d6c8e8322af9a3cc4594103762823f37532944e90bf57`
  - `davit_tiny_pneumonia_full_dataset.pth`: `2b5dd547e7987d3f3377f4414858ce80fe062c6a5c468b551310d2661d31851c`
- Baseline frontend SHA-256 checksums:
  - `frontend/analytics.html`: `7ef7b98bd9226e62c503a86f5c630f7ff3dc882274a71cc7e9ab4498c8b7ca6b`
  - `frontend/index.html`: `feb3e3fdd8b9d92acb131d229d982eb962319161e8be547d68926444125d5172`
  - `frontend/patient-records.html`: `eb7d349d90949dba89e516b79bdc9c875e1eed79f2ecad7f0ec5554ca4464e59`

## 3. Original Audit Findings & Root Causes

| # | Deficiency | Root Cause | Status |
| :--- | :--- | :--- | :--- |
| 1 | Insufficiently constrained `AnalysisRequest` (arbitrary strings for `model_ids`/`primary_model_id`, out-of-range `target_class_index`, duplicates, contradictory flags, silently ignored non-Grad-CAM requests in `quick` mode) | `AnalysisRequest` used untyped `str` model IDs, no duplicate/empty checks, no `target_class_index` bounds, and `pipeline.py` filtered `quick` explanations silently | **FIXED** |
| 2 | No server-enforced ceilings on XAI workload parameters (`lime_num_samples`, `shap_max_evals`, batch sizes, total combinations, aggregate cost) or `EngineConfig` self-validation | `config.py` lacked min/max bounds and `__post_init__` checks; `pipeline.py` passed request values directly without pre-load budget enforcement | **FIXED** |
| 3 | Local image files read into memory before checking size; pixel limits checked only after full pixel decode; no explicit `DecompressionBombWarning` error trap | `validation.py` called `path.read_bytes()` before `stat().st_size` and checked `width * height` after `img.load()` | **FIXED** |
| 4 | Any valid JPEG/PNG (including blank images or color photos) could proceed to classification | No input technical quality or radiographic suitability gate existed before segmentation/classification | **PARTIALLY FIXED** *(technical quality & `REJECTED`/`UNCERTAIN` gating fixed; real chest-vs-non-chest discriminator deferred — no verified classifier loaded & no real CXR cohort tested)* |
| 5 | Degraded segmentation masks (`<5%` or `>85%` coverage, missing lung, excessive overlap) returned `status="success"` and could feed lung-focused classification or severity | `segmentation.py` set `plausible_coverage` warnings without gating `status` or blocking downstream consumers | **FIXED** |
| 6 | Comparative pipeline retained all loaded models and intermediate tensors simultaneously; no LRU bound, no active lease protection, and no hook serialization lock for shared CAM | `pipeline.py` accumulated `loaded_entries` & `prepared_inputs` dicts across all models; `registry.py` used an unbounded dict | **FIXED** |
| 7 | Unexpected exceptions in XAI could overwrite succeeded predictions; raw `/Users/...` filesystem paths could leak in external errors; artifact save failures aborted XAI responses | `pipeline.py` lacked an inner `try/except` around `_run_explanation` and did not sanitize external errors | **FIXED** |

## 4. Exact Implemented Corrections

1. **Strict Request Validation (`backend/schemas.py`)**: Added `ModelId` (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`), `SuitabilityOutcome` (`ACCEPTED`, `REJECTED`, `UNCERTAIN`), `ConfigDict(extra="forbid")`, non-bool integer validators, `target_class_index in {0, 1}`, non-empty/duplicate-free `model_ids` & `explanations`, and `@model_validator` rejecting contradictory `quick`/`detailed`/`comparative` and `use_lung_focused_input` combinations.
2. **Resource-Limit Configuration (`backend/config.py`, `backend/ml/security.py`)**: Added `EngineConfig.__post_init__()` validation, image dimension/pixel limits, XAI min/max sample/eval/batch bounds, `max_selected_models=4`, `max_explanation_combinations=4`, and `max_estimated_xai_workload_units=1200`. `validate_request_budget()` rejects excessive requests before model loading. Note: `max_estimated_xai_workload_units` bounds abstract estimated work units (`CAM=5`, `LIME=num_samples`, `SHAP=max_evals`), **not** wall-clock execution timeouts.
3. **Secure Image Decoding (`backend/ml/validation.py`)**: Checks `stat().st_size` prior to `open().read(max+1)`, checks encoded format (`JPEG`/`PNG`) and dimensions prior to `verify()`/`load()`, traps `Image.DecompressionBombWarning` locally without modifying global `Image.MAX_IMAGE_PIXELS`, re-validates post-EXIF dimensions, and sanitizes errors.
4. **Chest X-Ray Suitability (`backend/ml/suitability.py`)**: Evaluates intensity statistics, contrast, exposure, clipping, and RGB channel divergence. Rejects blank, under/overexposed, degraded, and color non-radiograph images (`REJECTED`); returns `UNCERTAIN` for quality-passing grayscale images via conservative pluggable verifier (`allow_uncertain_inputs=False` default; `is_synthetic_test_input` cannot bypass).
5. **Segmentation Quality Gating (`backend/ml/segmentation.py`, `backend/ml/severity.py`, `backend/ml/pipeline.py`)**: Enforces dimensions, finiteness, binary integrity, non-empty masks, single-lung (`>=1%`) and combined (`5%–85%`) provisional coverage bounds, overlap (`<=20%`), and bounding span. Distinguishes `success`, `degraded`, `failed`, and `skipped`. Blocks `degraded`/`failed` masks from lung-focused classification (with explicit `fail` vs `fallback_to_original` policy) and experimental severity.
6. **Memory & Cache Management (`backend/ml/registry.py`, `backend/ml/pipeline.py`, `backend/ml/explainability/__init__.py`)**: Added `OrderedDict` LRU eviction (`max_cached_models`), `acquire_model()` execution lease tracking (preventing mid-execution eviction), per-model `exec_lock` + global `xai_serialized_execution` lock for CAM hook safety, and sequential per-model load/classify/explain/release execution in uncached mode.
7. **Error Isolation & Sanitization (`backend/ml/security.py`, `backend/ml/pipeline.py`, `backend/ml/explainability/__init__.py`)**: Added inner XAI exception isolation, non-fatal `OSError` artifact persistence isolation, `operations_summary` (`requested`, `executed`, `skipped`, `failed`), internal `logging`, and regex path stripping (`<path>`).

## 5. Files Created and Modified

- **Created**:
  - `backend/ml/security.py`
  - `backend/ml/suitability.py`
  - `tests/test_hardening_validation_and_limits.py`
  - `tests/test_hardening_suitability_and_gating.py`
  - `tests/test_hardening_memory_and_reliability.py`
  - `docs/PHASE_1_1_AUDIT_REPORT.md`
- **Modified**:
  - `backend/config.py`, `backend/schemas.py`, `backend/ml/validation.py`, `backend/ml/segmentation.py`, `backend/ml/registry.py`, `backend/ml/classification.py`, `backend/ml/severity.py`, `backend/ml/pipeline.py`, `backend/ml/explainability/__init__.py`, `backend/ml/explainability/lime_explainer.py`, `backend/ml/explainability/shap_explainer.py`
  - `scripts/run_inference.py`, `scripts/benchmark.py`
  - `tests/conftest.py`, `tests/test_classification_and_segmentation.py`, `tests/test_severity_and_pipeline.py` *(updated fixtures to pass `allow_uncertain_inputs=True` research config and valid `ModelId` failure simulation while preserving all original assertions and intent)*
  - `.env.example`, `AGENTS.md`, `README.md`, `docs/ML_PIPELINE.md`, `docs/BENCHMARKS.md`
- **Preserved untouched**: `frontend/*`, `models/*.pth`, `docs/PHASE_1_REPORT.md`, `v1-backup` branch.

## 6. Resource-Limit Configuration Summary

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `max_image_bytes` | `26,214,400` (25 MB) | Reject oversized uploads before full read |
| `max_image_width` / `height` / `pixels` | `8192` / `8192` / `40,000,000` | Reject oversized headers before pixel decode |
| `min_lime_samples` / `lime_num_samples` / `max_lime_samples` | `10` / `120` / `300` | Bound LIME CPU time (`~1.5–8.3 s` at 60 samples) |
| `lime_batch_size` / `max_lime_batch_size` | `16` / `32` | Bound batch memory during LIME perturbations |
| `min_shap_evals` / `shap_max_evals` / `max_shap_evals` | `8` / `64` / `128` | Bound SHAP CPU evaluations |
| `shap_batch_size` / `max_shap_batch_size` | `8` / `16` | Bound batch memory during SHAP perturbations |
| `max_selected_models` / `max_explanation_combinations` | `4` / `4` | Prevent accidental 16-combination CPU/RAM spikes |
| `max_estimated_xai_workload_units` | `1,200` | Abstract aggregate budget ceiling (not wall-clock timeout) |
| `max_cached_models` | `4` | Configurable LRU bound on cached classifiers |

## 7. Verification & Regression Results

- `python scripts/verify_models.py`: **Exit 0** — All 4 checkpoints (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`) `VERIFIED`.
- `python -m pytest -v tests/`: **`52 passed, 0 failed, 0 skipped, 5 warnings in 41.39s`** (`37` baseline tests + `15` new Phase 1.1 regression tests; all `16` model–XAI combinations verified passing).
- `python scripts/benchmark.py`: **Exit 0** — See [BENCHMARKS.md](BENCHMARKS.md) for full breakdown.
  - Validation: `2.29 ms`; Suitability: `9.53 ms`; Quick E2E: `1,467.55 ms` (vs Phase 1 `1,477.82 ms`).
  - Cached comparative (subprocess): `6,580.84 ms` cold / `2,007.52 ms` warm, End RSS `1,937.84 MB`, Peak RSS `1,937.98 MB`.
  - Uncached comparative (subprocess): `6,078.47 ms` cold / `5,948.75 ms` second run, End RSS `1,154.34 MB` (`-783.50 MB` steady-state), Peak RSS `1,999.97 MB`.

## 8. Remaining Defects, Limitations & Deferred Phase 1.2 Work

- **Limitations / Unverified Items**:
  1. No de-identified real clinical chest X-ray dataset was present locally; suitability returns `UNCERTAIN` on quality-passing grayscale images by design until a verified radiograph discriminator is evaluated.
  2. Oracle Cloud Linux ARM64 compatibility has not been tested in that environment.
- **Deferred Phase 1.2 Scientific Tasks**:
  1. Geometric attribution alignment refinement.
  2. Signed LIME and SHAP visualization.
  3. Attribution interpretation quality metrics.
  4. Scientific preprocessing reproducibility verification against training scripts.
  5. Model parameter-count and metadata refinement.
  6. Automatic affected-area and RALE severity methodology.
  7. Research evaluation on de-identified clinical radiographs.

## 9. Final Core Inference Readiness Assessment

The Phase 1.1 inference engine is **HARDENED AND VERIFIED** for controlled CPU-first research execution (`52/52` tests passing, strict request/budget/image/suitability/segmentation gating active, cached & uncached execution verified). It remains a research-stage decision-support engine and is not cleared for unsupervised clinical use.
