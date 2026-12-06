# RadiLens V2 — ML Pipeline Architecture (Phase 1.1 Hardened)

## 1. Stage Breakdown

1. **Strict Request & Budget Validation (`backend/schemas.py`, `backend/ml/security.py`)**
   - `AnalysisRequest` enforces `ModelId` (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`), `AnalysisMode` (`quick`, `detailed`, `comparative`), `XAITechnique`, non-empty & duplicate-free lists, `target_class_index in {0, 1}`, non-bool positive integers, and `extra="forbid"`.
   - Rejects contradictory combinations (e.g., `use_lung_focused_input=True` with `run_segmentation=False`, `quick` mode with multiple models or non-Grad-CAM XAI, `comparative` mode with `<2` models).
   - `validate_request_budget()` enforces server-controlled `EngineConfig` ceilings (`max_lime_samples`, `max_shap_evals`, `max_explanation_combinations`, `max_estimated_xai_workload_units`) **before** image decoding or model loading.

2. **Secure Pre-Decode Image Validation (`backend/ml/validation.py`)**
   - Validates source type, checks `stat().st_size` before reading local files, reads bounded bytes, inspects header format (`JPEG`/`PNG`) and dimensions before calling `verify()`/`load()`, traps `Image.DecompressionBombWarning` locally without disabling Pillow's global `MAX_IMAGE_PIXELS`, normalizes EXIF orientation, and converts to `RGB`.

3. **Chest X-Ray Suitability Assessment (`backend/ml/suitability.py`)**
   - Returns `ACCEPTED`, `REJECTED`, or `UNCERTAIN`.
   - Rejects blank, extremely underexposed/overexposed, low-contrast/degraded, and strongly chromatic color images.
   - Without a validated chest radiograph discriminator, grayscale images passing technical checks return `UNCERTAIN` and are blocked by default (`EngineConfig.allow_uncertain_inputs=False`); untrusted request fields (`is_synthetic_test_input`) cannot bypass this gate.

4. **Lung Segmentation & Quality Gating (`backend/ml/segmentation.py`)**
   - Uses pretrained `torchxrayvision.baseline_models.chestx_det.PSPNet` (`512×512` input scaled to `[-1024, 1024]`) with square zero-padding/unpadding to preserve aspect ratio.
   - Outputs `success`, `degraded`, `failed`, or `skipped` based on mask dimensions, finiteness, binary validity, non-empty masks, single/combined lung coverage (`5%–85%` provisional), overlap (`<=20%` provisional), and spatial span.
   - Degraded or failed masks are never passed to severity or lung-focused classification; `segmentation_fallback_policy` (`"fail"` default or `"fallback_to_original"`) governs explicit fallback behavior.

5. **Memory-Efficient Classification & On-Demand XAI (`backend/ml/registry.py`, `backend/ml/pipeline.py`)**
   - `ModelRegistry` uses an LRU `OrderedDict` (`max_cached_models`), execution lease tracking (`acquire_model`) preventing eviction during active inference, and per-model + global XAI serialization locks.
   - When `cache_models=False`, models are loaded, classified, explained, and released one classifier at a time without retaining multiple models simultaneously.
   - Shared `preprocess_rgb_batch()` ensures LIME and SHAP perturbation wrappers reproduce classifier normalization.

6. **Experimental Severity (`backend/ml/severity.py`)**
   - Computes `affected_lung_percentage` only when segmentation status is `success` and a caller-supplied candidate lesion mask is provided (`rale_inspired_score_out_of_16=None`, `severity_category="UNAVAILABLE_EXPERIMENTAL"`).

7. **Structured Error Handling & Sanitization (`backend/ml/security.py`, `backend/ml/pipeline.py`)**
   - Internal logs retain full diagnostic context while external error messages strip absolute filesystem paths and stack traces. `operations_summary` records `requested`, `executed`, `skipped`, and `failed` stages.
