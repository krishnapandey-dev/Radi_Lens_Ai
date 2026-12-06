# RadiLens V2 — Phase 1.2 Scientific Correctness, XAI Refinement and Reproducibility Report

## 1. Baseline Environment & Git Commit

- **Repository**: `https://github.com/krishnapandey-dev/Radi_Lens_Ai`
- **Baseline Commit (`main` / `origin/main`)**: `9bc07fe663f13166d13837234ea7d0a5782e0774`
- **Legacy Backup Branch (`origin/v1-backup`)**: `325c90e274b7f16a24c67040ec7450cb3909e5a4` (preserved untouched)
- **Host & OS**: MacBook Air (`macOS-26.7.1-arm64-arm-64bit`, Apple M1, 8 logical cores, 8.0 GiB RAM)
- **Python Environment**: `.venv` (Python `3.11.15`, PyTorch `2.15.0`, Torchvision `0.29.2`, `timm==1.0.31`, `torchxrayvision==1.5.7`, `grad-cam==1.5.7`, `lime==0.2.0.1`, `shap==0.51.0`), `pip check` exited `0`.

## 2. Baseline Verification Results

- `python scripts/verify_models.py`: All 4 models `VERIFIED`.
- `python -m pytest -v tests/`: **`52 passed, 0 failed, 0 skipped`** (`42.14s`).
- All 4 `models/*.pth` and 3 `frontend/*.html` SHA-256 hashes verified unchanged.

## 3. Component Readiness Classification

| Component | Classification | Summary |
| :--- | :--- | :--- |
| Geometric forward & inverse spatial mapping (`geometry.py`) | **VERIFIED TECHNICALLY** | Landmark recovery, non-square direct/center-crop bounds, binary nearest-neighbor, and EXIF orientation tracking verified. |
| Signed LIME (`SLIC`) & SHAP (`PartitionExplainer`) attribution | **VERIFIED TECHNICALLY** | Symmetric diverging scale, separate pos/neg overlays, `.npz` raw arrays, LIME $R^2$, and SHAP additivity residual (`0.0` on tested samples) verified. |
| Grad-CAM & Grad-CAM++ across all 4 classifiers | **VERIFIED TECHNICALLY** | Verified NCHW target layers (`layer4[-1]`, `features.norm5`, `features[29]`, `stages[-1]`), zero-map handling, hook cleanup, and execution locks. |
| Model parameter & buffer metadata audit | **VERIFIED TECHNICALLY** | Corrected `ResNet18` (`11,177,538` params + `9,620` buffers) and `DenseNet121` (`6,955,906` params + `83,769` buffers) from instantiated `nn.Module`. |
| TorchXRayVision `PSPNet` lung segmentation | **VERIFIED AGAINST REFERENCE DATA** *(qualitative/coverage)* | Validated on 4 public de-identified CXRs (`25.90%–46.29%` coverage, `0.0` overlap); pixel-level Dice/IoU remains unmeasured without ground-truth lung masks. |
| Classifier preprocessing pipeline | **IMPLEMENTED BUT UNVERIFIED** | `224×224` input confirmed; ImageNet mean/std and resize vs center-crop remain `provisional` because original training notebooks are absent. |
| Classification thresholds (`ResNet18`, `VGG16` `0.50`; `DenseNet121` `0.40`; `DaViT-Tiny` `0.50`) | **IMPLEMENTED BUT UNVERIFIED** | Preserved exactly as stored (`DenseNet121`/`DaViT-Tiny` in checkpoint metadata; `ResNet18`/`VGG16` provisional default); no validation-cohort calibration performed. |
| Experimental affected-area & attribution-coverage proxy | **EXPERIMENTAL** | Geometric affected-area math verified; attribution proxy cleanly separated; no automated lesion segmentation exists. |
| RALE-inspired severity scoring (`?/16`) | **BLOCKED** | V1 report (`Table 3.1/3.2`) and `v1-backup:ai-service/model.py` mapped confidence percentages to `0/1/3/6`, not radiographic extent; clinically verified 16-point formula unavailable. |

## 4. Scientific Audit Findings & Implemented Corrections

1. **Geometric Spatial Alignment (`backend/ml/geometry.py`, `backend/ml/preprocessing.py`, `backend/ml/explainability/__init__.py`)**:
   - Replaced naive `(224, 224) -> (orig_W, orig_H)` stretching with `SpatialTransform` tracking encoded size, EXIF transpose, resized dimensions, `(scale_x, scale_y)`, `crop_box`, `padding_box`, and `observed_region_in_normalized`.
   - `inverse_map_to_original()` projects classifier attributions strictly into the observed field (`np.nan` and dimmed overlay outside crop bounds) using `cv2.INTER_LINEAR` (continuous) or `cv2.INTER_NEAREST` (binary).
2. **Signed LIME & SHAP Attributions (`backend/ml/explainability/{__init__.py,lime_explainer.py,shap_explainer.py}`)**:
   - Preserved signed superpixel weights (LIME) and summed RGB SHAP attributions (`PartitionExplainer`, `Image("inpaint_telea")`).
   - Added symmetric diverging visualization (`[-v_abs_max, +v_abs_max]`), separate positive-only and negative-only overlays, compressed `.npz` raw numerical artifacts, LIME `local_r2_score`, and SHAP `additivity_residual`.
   - Non-negative Grad-CAM/Grad-CAM++ never fabricate signed maps (`positive_map_path=None`, `negative_map_path=None`).
3. **XAI Quality Evaluation (`backend/ml/explainability/evaluation.py`)**:
   - Added finiteness/degeneracy sanity diagnostics, bounded Gaussian perturbation sensitivity, and bounded deletion-curve helpers.
4. **Model Parameter Accuracy (`backend/ml/checkpoint_loader.py`, `backend/ml/registry.py`, `backend/schemas.py`, `docs/MODEL_INVENTORY.md`)**:
   - Computed `parameter_count` (`total_parameters`), `trainable_parameter_count`, `registered_buffer_elements`, and `state_dict_tensor_elements` from instantiated `nn.Module` objects.
5. **Attribution Proxy Separation (`backend/ml/severity.py`)**:
   - Added opt-in `compute_attribution_coverage_proxy()`, cleanly separated from `affected_lung_percentage` and `severity_category="UNAVAILABLE_EXPERIMENTAL"`.

## 5. Files Created and Modified

- **Created**:
  - `docs/TECHNICAL_BACKLOG.md` (preserving `INF-001` through `INF-005` as `OPEN`)
  - `docs/PHASE_1_2_SCIENTIFIC_REPORT.md`
  - `backend/ml/geometry.py`
  - `backend/ml/explainability/evaluation.py`
  - `scripts/evaluate_public_sample.py`
  - `tests/test_scientific_xai_and_geometry.py`
- **Modified**:
  - `backend/schemas.py`, `backend/ml/checkpoint_loader.py`, `backend/ml/registry.py`, `backend/ml/validation.py`, `backend/ml/preprocessing.py`, `backend/ml/severity.py`, `backend/ml/pipeline.py`
  - `backend/ml/explainability/{__init__.py,gradcam.py,gradcam_plus.py,lime_explainer.py,shap_explainer.py}`
  - `scripts/benchmark.py`
  - `tests/{test_classification_and_segmentation.py,test_validation_and_preprocessing.py,test_explainability_matrix.py,test_hardening_memory_and_reliability.py}`
  - `.gitignore` (ignores `data/`), `docs/{MODEL_INVENTORY.md,ML_PIPELINE.md,BENCHMARKS.md}`, `README.md`
- **Preserved untouched**: `frontend/*`, `models/*.pth`, `docs/PHASE_1_REPORT.md`, `docs/PHASE_1_1_AUDIT_REPORT.md`, `v1-backup` branch.

## 6. Preprocessing & Classification Threshold Provenance

- **Preprocessing**: Archival review (`RadiLens.pdf`, `project_report/*.pdf`, `v1-backup:ai-service/model.py`) confirms `224×224` input dimensions (`resnet18`, `densenet121`, `davit_tiny` checkpoint `image_size=224`; `vgg16` `(4096, 25088)` FC shape) and qualitative resizing/normalization/training augmentations (rotation, flipping, scaling; excluded at inference). Exact normalization mean/std and resize-vs-center-crop code remain `provisional` because original training notebooks are absent.
- **Thresholds**: `NORMAL: 0, PNEUMONIA: 1` confirmed in all 4 checkpoints; `densenet121` (`0.40`) and `davit_tiny` (`0.50`) confirmed from checkpoint metadata; `resnet18` (`0.50`) and `vgg16` (`0.50`) are `provisional_default`.

## 7. Real Public Chest X-Ray Evaluation (`scripts/evaluate_public_sample.py`)

- **Dataset Source & License**: 4 de-identified public chest radiographs downloaded from `https://github.com/mlmed/torchxrayvision/tree/master/tests` (TorchXRayVision testing assets under Apache-2.0; NIH ChestX-ray8 samples `00000001_000.png`, `00027426_000.png` CC0 1.0 Public Domain; `16747_3_1.jpg`; `covid-19-pneumonia-58-prior.jpg` from `ieee8023/covid-chestxray-dataset`). Stored outside Git in `data/public_eval/`.
- **Execution Mode**: Controlled server-side research config (`allow_uncertain_inputs=True`), all outputs flagged `unvalidated_research_output=True`.
- **Observations (4 images — convenience sample, NOT clinical accuracy validation)**:
  - **Decoding & Suitability**: All 4 passed decoding (`PNG 512×512`, `JPEG 1036×885`, `JPEG 2373×2373`) and technical quality checks (`UNCERTAIN`, `0` false technical rejections).
  - **Lung Segmentation (`PSPNet`)**: All 4 succeeded (`status="success"`, `0.0000` overlap, combined lung coverage `0.3226`, `0.3269`, `0.4629`, `0.2590`).
  - **4-Model Predictions**:
    - `00000001_000.png`: `3/4 PNEUMONIA` (`resnet18=0.6707`, `densenet121=0.7021`, `vgg16=0.9709`) vs `davit_tiny=0.2268` (`NORMAL`).
    - `00027426_000.png`: `2–2 TIE` (`resnet18=0.8553`, `densenet121=0.6794` vs `vgg16=0.0259`, `davit_tiny=0.0576`).
    - `16747_3_1.jpg`: `4/4 PNEUMONIA` (`0.9584`, `0.8996`, `0.9532`, `0.5460`).
    - `covid-19-pneumonia-58-prior.jpg`: `1/4 PNEUMONIA` (`resnet18=0.5953`) vs `3/4 NORMAL` (`densenet121=0.3284`, `vgg16=0.4022`, `davit_tiny=0.2723`) — illustrating domain shift on COVID-19 pneumonia and why clinical validation is essential.
  - **16-Combination XAI on Real Radiographs**: Executed all 16 combinations on `00000001_000.png` and `covid-19-pneumonia-58-prior.jpg` (`32/32` succeeded; LIME `local_r2_score=0.8738` and SHAP `additivity_residual=0.0` on `davit_tiny` for `covid-19-pneumonia-58-prior.jpg`).

## 8. Complete Test Results & 4×4 XAI Matrix

- `python -m pytest -v tests/`: **`62 passed, 0 failed, 0 skipped, 5 warnings in 46.03s`** (`52` Phase 1.1 tests + `10` new Phase 1.2 scientific/geometry tests).
- All 16 `(4 classifiers × 4 XAI)` combinations passed in both `pytest` (synthetic) and `evaluate_public_sample.py` (real public CXRs).

## 9. Updated Benchmark Summary

See [BENCHMARKS.md](BENCHMARKS.md) for full tables:
- Geometric inverse map (`512×512`): `0.69 ms`; Signed 4-overlay rendering: `49.05 ms`.
- Quick E2E: `1,463.48 ms` (vs Phase 1.1 `1,467.55 ms`).
- Comparative Cached (subprocess): `5,832.64 ms` cold / `2,221.83 ms` warm, End RSS `2,004.38 MB`, Peak `2,004.50 MB`.
- Comparative Uncached (subprocess): `6,177.75 ms` cold / `6,355.66 ms` second run, End RSS `981.81 MB`, Peak `2,232.86 MB`.

## 10. Limitations, Open Technical Backlog & Readiness

- **Scientific Limitations**: No independent held-out pneumonia test set with ground-truth lung/lesion masks was available; training transforms remain unverified (`provisional`); RALE 16-point scoring remains unimplemented/blocked without a verified clinical formula.
- **Open Technical Backlog**: `INF-001` through `INF-005` remain `OPEN` in [TECHNICAL_BACKLOG.md](TECHNICAL_BACKLOG.md) and must be addressed prior to public API deployment.
- **Deployment Limitation**: Oracle Cloud Linux ARM64 compatibility has not been verified on Linux ARM64.
- **Readiness**: Phase 1.2 core inference, spatial alignment, and signed XAI pipelines are **VERIFIED TECHNICALLY** for controlled research use; not cleared for autonomous clinical diagnosis.
