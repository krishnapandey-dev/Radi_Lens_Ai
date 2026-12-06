# RadiLens V2 — Phase 1 Implementation Report

**Status**: Completed (Phase 1 AI Inference Engine only)  
**Machine**: MacBook Air (`macOS-26.7.1-arm64-arm-64bit`, Apple M1, 8 logical cores, 8.0 GiB RAM)  
**Python Environment**: `.venv` (Python `3.11.15`, CPU baseline; Apple MPS available and smoke-tested)  
**Repository**: `https://github.com/krishnapandey-dev/Radi_Lens_Ai` (`main` at `a6bad9f`, `v1-backup` preserved at `325c90e`)

---

## 1. Feature Readiness Summary

| Component | Classification | Notes |
| :--- | :--- | :--- |
| Checkpoint inspection & strict loading (`ResNet18`, `DenseNet121`, `VGG16`, `DaViT-Tiny`) | **VERIFIED** | All 4 load via `weights_only=True`, SHA-256 checked, finite float32 tensors, strict `load_state_dict`, synthetic forward passes valid. |
| Model registry & lazy single-instance caching | **VERIFIED** | Verified caching identity, unloading, missing/incompatible checkpoint rejection. |
| Decoded-content image validation & EXIF normalization | **VERIFIED** | Rejects empty, corrupt, oversized, and non-JPEG/PNG payloads regardless of filename extension. |
| Configurable 224×224 preprocessing | **IMPLEMENTED BUT UNVERIFIED** | Technical pipeline is verified (`direct_bilinear` and `resize_256_center_crop_224`), **but** original training transforms are unconfirmed because training notebooks are absent (`provenance="provisional"`). |
| TorchXRayVision `PSPNet` lung segmentation | **VERIFIED** (technical) | Verified on square & non-square synthetic inputs with letterbox padding/unpadding, finite masks, and explicit failure handling; real clinical chest X-ray dataset evaluation remains unexecuted. |
| Single-model & comparative classification engine | **VERIFIED** | Verified probabilities sum to 1.0, model-specific thresholds, disagreement reporting, partial/total failure isolation. |
| 4×4 Explainable AI matrix (Grad-CAM, Grad-CAM++, LIME, SHAP) | **VERIFIED** | All 16 combinations executed and verified on CPU with `(W, H)` aligned overlays and deterministic LIME/SHAP seeds. |
| Experimental affected-lung area & RALE severity interface | **IMPLEMENTED BUT UNVERIFIED** | Geometric affected-lung percentage is verified with caller-supplied candidate masks; original RALE formula/thresholds are unavailable (`severity_category="UNAVAILABLE_EXPERIMENTAL"`). |
| Unified pipeline (`quick`, `detailed`, `comparative`) & Pydantic schemas | **VERIFIED** | End-to-end execution and JSON round-trip serialization verified across all 3 modes. |
| Oracle Cloud Linux ARM64 deployment | **IMPLEMENTED BUT UNVERIFIED** | Engine defaults to pure CPU execution, **but** Linux ARM64 compatibility has not been tested in an Oracle ARM64 environment. |

---

## 2. Files Created and Modified

- **Engine (`backend/`)**:
  - `backend/__init__.py`
  - `backend/config.py`
  - `backend/schemas.py`
  - `backend/ml/__init__.py`
  - `backend/ml/architectures.py`
  - `backend/ml/checkpoint_loader.py`
  - `backend/ml/registry.py`
  - `backend/ml/validation.py`
  - `backend/ml/preprocessing.py`
  - `backend/ml/segmentation.py`
  - `backend/ml/classification.py`
  - `backend/ml/severity.py`
  - `backend/ml/pipeline.py`
  - `backend/ml/explainability/__init__.py`
  - `backend/ml/explainability/gradcam.py`
  - `backend/ml/explainability/gradcam_plus.py`
  - `backend/ml/explainability/lime_explainer.py`
  - `backend/ml/explainability/shap_explainer.py`
- **Scripts (`scripts/`)**:
  - `scripts/verify_models.py`
  - `scripts/run_inference.py`
  - `scripts/benchmark.py`
- **Tests (`tests/`)**:
  - `tests/conftest.py`
  - `tests/test_checkpoints_and_registry.py`
  - `tests/test_validation_and_preprocessing.py`
  - `tests/test_classification_and_segmentation.py`
  - `tests/test_explainability_matrix.py`
  - `tests/test_severity_and_pipeline.py`
- **Docs & Config**:
  - `docs/PROJECT_CONTEXT.md`
  - `docs/MODEL_INVENTORY.md`
  - `docs/ML_PIPELINE.md`
  - `docs/BENCHMARKS.md`
  - `docs/PHASE_1_REPORT.md`
  - `requirements.txt`
  - `AGENTS.md`
  - `.env.example`
  - `.gitignore` (updated to exclude `outputs/`, `.pytest_cache/`, `.torchxrayvision/`, `data/private/`, `datasets/`)
  - `README.md`
- **Preserved untouched**: `frontend/*` (`index.html`, `patient-records.html`, `analytics.html`) and `models/*.pth`.

---

## 3. Final Project Structure

```text
Radi_Lens_Ai/
├── frontend/
│   ├── analytics.html
│   ├── index.html
│   └── patient-records.html
├── models/                       (gitignored)
│   ├── davit_tiny_pneumonia_full_dataset.pth
│   ├── densenet121_pneumonia_full_dataset.pth
│   ├── resnet18_pneumonia_full_dataset.pth
│   └── vgg16_pneumonia_full_dataset.pth
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   └── ml/
│       ├── __init__.py
│       ├── architectures.py
│       ├── checkpoint_loader.py
│       ├── classification.py
│       ├── pipeline.py
│       ├── preprocessing.py
│       ├── registry.py
│       ├── segmentation.py
│       ├── severity.py
│       ├── validation.py
│       └── explainability/
│           ├── __init__.py
│           ├── gradcam.py
│           ├── gradcam_plus.py
│           ├── lime_explainer.py
│           └── shap_explainer.py
├── scripts/
│   ├── benchmark.py
│   ├── run_inference.py
│   └── verify_models.py
├── tests/
│   ├── conftest.py
│   ├── test_checkpoints_and_registry.py
│   ├── test_classification_and_segmentation.py
│   ├── test_explainability_matrix.py
│   ├── test_severity_and_pipeline.py
│   └── test_validation_and_preprocessing.py
├── docs/
│   ├── BENCHMARKS.md
│   ├── ML_PIPELINE.md
│   ├── MODEL_INVENTORY.md
│   ├── PHASE_1_REPORT.md
│   └── PROJECT_CONTEXT.md
├── outputs/                      (gitignored)
├── .venv/                        (gitignored)
├── .env.example
├── .gitignore
├── AGENTS.md
├── README.md
└── requirements.txt
```

---

## 4. Installed Dependency Versions (`.venv`, Python 3.11.15)

| Package | Version |
| :--- | :--- |
| `torch` | `2.15.0` |
| `torchvision` | `0.29.2` |
| `timm` | `1.0.31` |
| `torchxrayvision` | `1.5.7` |
| `numpy` | `2.4.6` |
| `pillow` | `13.0.0` |
| `opencv-python-headless` | `5.1.0.95` |
| `scikit-learn` | `1.9.1` |
| `scikit-image` | `0.26.0` |
| `matplotlib` | `3.11.2` |
| `grad-cam` | `1.5.7` |
| `lime` | `0.2.0.1` |
| `shap` | `0.51.0` |
| `pydantic` | `2.14.4` |
| `pytest` | `9.2.0` |
| `psutil` | `7.2.2` |

`pip check` exited `0` (`No broken requirements found.`).

---

## 5. Checkpoint Metadata & Verified Architecture Compatibility

| Model ID | SHA-256 | Size (MB) | Epoch | Val Loss | Val Acc (%) | Threshold | Parameters | Target Layer |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `resnet18` | `1b219c5edff84478f63c49563b8bd83b181d510c770aa5c1ba005c6f3bd2b94a` | 42.72 | 4 | 0.3166 | 85.74 | `0.50` *(provisional)* | 11,187,158 | `layer4[-1]` (`BasicBlock`) |
| `densenet121` | `a878b90ea93b6d413655798bd94b6b43e5bbee3cc99eef6fe04602560239d3c9` | 27.13 | 5 | 0.3122 | 85.04 | `0.40` *(checkpoint)* | 7,039,675 | `features.norm5` (`BatchNorm2d`) |
| `vgg16` | `7872ed4b35adf718ce7d6c8e8322af9a3cc4594103762823f37532944e90bf57` | 512.21 | 4 | 0.3100 | 86.39 | `0.50` *(provisional)* | 134,268,738 | `features[29]` (`ReLU`) |
| `davit_tiny` | `2b5dd547e7987d3f3377f4414858ce80fe062c6a5c468b551310d2661d31851c` | 105.34 | 4 | 0.3008 | 86.35 | `0.50` *(checkpoint)* | 27,592,706 | `stages[-1]` (`DaVitStage`) |

All four checkpoints have `class_names = ['NORMAL', 'PNEUMONIA']` (`NORMAL: 0`, `PNEUMONIA: 1`), loaded with `weights_only=True` and `strict=True`.

---

## 6. Actual Test Commands & Results

1. `python scripts/verify_models.py` — **Exit 0**: All 4 models reported `status: "VERIFIED"`, `logits.shape = [1, 2]`, `probability_sum = 1.0`.
2. `pytest -v tests/` — **Exit 0**: **`37 passed, 7 warnings in 40.60s`** (all 4 checkpoint loads, strict weight mismatch & NaN rejection, Apple MPS smoke test, decoded content validation & EXIF normalization, preprocessing & batch parity, non-square `320×240` segmentation & explicit failure handling, all 16 model–XAI combinations & `(320, 240)` overlay alignment, LIME/SHAP seed determinism, experimental severity, and `quick`/`detailed`/`comparative` failure isolation & JSON round-trip).
3. `python scripts/benchmark.py` — **Exit 0** (`outputs/benchmarks/phase1_cpu_benchmark.json`).
4. `python scripts/run_inference.py --image outputs/smoke_synthetic.png --mode quick --primary-model resnet18 --xai gradcam --synthetic` — **Exit 0** (`status: "success"`, `errors: []`).

---

## 7. 4×4 Explainable AI Compatibility Matrix (CPU Verified)

| Model | Grad-CAM | Grad-CAM++ | LIME (`SLIC`, seeded) | SHAP (`PartitionExplainer`, `inpaint_telea`) |
| :--- | :--- | :--- | :--- | :--- |
| `resnet18` | **VERIFIED** (`114.86 ms`) | **VERIFIED** (`46.73 ms`) | **VERIFIED** (`1,870.98 ms`) | **VERIFIED** (`4,214.61 ms`) |
| `densenet121` | **VERIFIED** (`99.71 ms`) | **VERIFIED** (`111.39 ms`) | **VERIFIED** (`5,260.79 ms`) | **VERIFIED** (`1,544.45 ms`) |
| `vgg16` | **VERIFIED** (`345.13 ms`) | **VERIFIED** (`274.73 ms`) | **VERIFIED** (`8,050.92 ms`) | **VERIFIED** (`5,111.36 ms`) |
| `davit_tiny` | **VERIFIED** (`553.38 ms`) | **VERIFIED** (`495.02 ms`) | **VERIFIED** (`3,413.82 ms`) | **VERIFIED** (`4,912.11 ms`) |

> Benchmark budgets: LIME `num_samples=60`; SHAP `max_evals=32, batch_size=8`.

---

## 8. Model Inference, Segmentation, Severity & Benchmark Summary

- **Classification**: All 4 models execute on CPU (`14.70–222.92 ms` warm mean inference). Disagreement and individual model errors are surfaced explicitly in `ModelComparison`.
- **Segmentation**: `torchxrayvision.baseline_models.chestx_det.PSPNet` extracts `Left Lung` and `Right Lung` masks. Non-square inputs are letterbox-padded to square before `512×512` inference and un-padded back to exact `(W, H)` (`1,975.63 ms` cold, `1,245.89 ms` warm mean). Quality indicators flag implausible coverage (`<5%` or `>85%`).
- **Severity**: `ExperimentalAffectedAreaAssessor` calculates affected lung percentage only when given a valid lung mask and a caller-supplied candidate lesion mask. Without a verified clinical quadrant scoring formula, `rale_inspired_score_out_of_16` is `None` and `severity_category` is `"UNAVAILABLE_EXPERIMENTAL"`.
- **Process Memory**: Baseline RSS `563.39 MB`; Peak RSS `2,335.75 MB` (driven by VGG16's `512.21 MB` checkpoint / `134.3M` parameters + LIME/SHAP batches). End-to-end `quick` mode (`resnet18 + PSPNet + Grad-CAM`): `1,477.82 ms`; `comparative` mode (all 4 classifiers + `PSPNet`): `5,476.14 ms`.

---

## 9. Known Limitations, Unresolved Assumptions & Deployment Concerns

1. **Unverified Training Preprocessing**: Training scripts/notebooks are absent; `Direct Bilinear` vs `Resize(256)+CenterCrop(224)` and exact normalization stats are marked `provisional`.
2. **Unverified Decision Thresholds for ResNet18 & VGG16**: Neither checkpoint embeds a `threshold` key; `0.50` is a provisional default.
3. **Unverified Lung-Focused Classification**: Applying lung masks before classification (`use_lung_focused_input=True`) is disabled by default because models were likely trained on unmasked radiographs.
4. **Experimental Severity Only**: No clinically validated RALE score or lesion detector exists in Phase 1.
5. **No Real De-Identified Clinical Evaluation Set**: Tests and benchmarks ran on synthetic chest-like images; clinical sensitivity/specificity are not measured here.
6. **Memory & Cloud Sizing**: Keeping all 4 models + PSPNet cached simultaneously requires >2.3 GiB RAM. Constrained 1–2 GiB cloud servers should set `RADILENS_CACHE_MODELS=false` or unload `vgg16` between comparative requests. Oracle Cloud Linux ARM64 compatibility remains unverified until tested on Linux ARM64.

---

## 10. Running Locally

```bash
source .venv/bin/activate
python scripts/verify_models.py
pytest -v tests/
python scripts/benchmark.py
python scripts/run_inference.py --image /path/to/chest_xray.png --mode comparative --xai gradcam
```
