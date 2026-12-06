# RadiLens V2 — ML Pipeline Architecture (Phase 1.2 Scientific Refinement)

## 1. Stage Breakdown

1. **Strict Request & Budget Validation (`backend/schemas.py`, `backend/ml/security.py`)**
   - `AnalysisRequest` enforces `ModelId`, `AnalysisMode`, `XAITechnique`, non-empty & duplicate-free lists, `target_class_index in {0, 1}`, and `extra="forbid"`.
   - `validate_request_budget()` enforces server-controlled `EngineConfig` ceilings before decoding or loading weights.

2. **Secure Pre-Decode Image Validation (`backend/ml/validation.py`)**
   - Checks `stat().st_size` before reading local files, checks header format (`JPEG`/`PNG`) and dimensions prior to `verify()`/`load()`, traps `Image.DecompressionBombWarning` locally, records `encoded_width/height` and `exif_transposed`, and converts to `RGB`.

3. **Chest X-Ray Suitability Assessment (`backend/ml/suitability.py`)**
   - Returns `ACCEPTED`, `REJECTED`, or `UNCERTAIN`. Quality-passing grayscale images default to `UNCERTAIN` and are blocked unless server-side `allow_uncertain_inputs=True` is configured.

4. **Lung Segmentation & Quality Gating (`backend/ml/segmentation.py`)**
   - Pretrained `torchxrayvision.baseline_models.chestx_det.PSPNet` (`512×512` input scaled to `[-1024, 1024]`) with square zero-padding/unpadding.
   - Outputs `success`, `degraded`, `failed`, or `skipped`. Degraded/failed masks are excluded from severity and lung-focused classification (`segmentation_fallback_policy`: `"fail"` default or `"fallback_to_original"`).

5. **Preprocessing & Geometric Transform Tracking (`backend/ml/preprocessing.py`, `backend/ml/geometry.py`)**
   - Per-model configurable `PreprocessingSpec` (`provenance="provisional"`).
   - `compute_spatial_transform()` records encoded, EXIF-normalized, resized, cropped, and classifier-input coordinates (`SpatialTransform`), and `inverse_map_to_original()` projects classifier attributions strictly into the observed region (`NaN` outside, dimmed border in visual overlays).

6. **Classification & On-Demand Signed/Unsigned XAI (`backend/ml/classification.py`, `backend/ml/explainability/`)**
   - **Grad-CAM / Grad-CAM++**: `non_negative_activation` (`[0, 1]`), serialized execution lock, no fabricated positive/negative splits.
   - **LIME (`SLIC`) / SHAP (`PartitionExplainer`, `inpaint_telea`)**: `signed_contribution`, symmetric scale `[-v_abs_max, +v_abs_max]`, generating combined diverging, positive-only, negative-only overlays, and compressed `.npz` raw artifacts, plus LIME $R^2$ surrogate fidelity and SHAP additivity residuals.
   - Quality evaluation utilities in `backend/ml/explainability/evaluation.py`.

7. **Experimental Severity & Attribution Proxy (`backend/ml/severity.py`)**
   - `ExperimentalAffectedAreaAssessor` computes `affected_lung_percentage` only with a valid lung mask and caller-supplied candidate lesion mask (`rale_inspired_score_out_of_16=None`, `severity_category="UNAVAILABLE_EXPERIMENTAL"`).
   - Optional `compute_attribution_coverage_proxy()` computes lung coverage of a thresholded attribution map as a separately named experimental research proxy.

## 2. Model Lifecycle, Single-Flight Caching & Reference Release (Phase 1.1.A)

- **Isolated Per-Model Execution Frame (`backend/ml/pipeline.py`)**: `RadiLensPipeline.analyze()` delegates each model's acquisition, preprocessing, classification, and XAI execution to `_execute_single_model(...)`. On uncached mode (`cache_models=False` or `max_cached_models=0`), the strong `LoadedModelEntry`, `nn.Module`, input tensors, and any exception tracebacks are destroyed upon returning from `_execute_single_model(...)` before the next model begins loading.
- **Prompt Temporary Weight & XAI Cleanup (`backend/ml/checkpoint_loader.py`, `backend/ml/explainability/__init__.py`)**: `inspect_checkpoint()` releases the loaded `raw_obj` once metadata and `state_dict` are extracted, `_load_fresh_entry()` drops `state_dict` right after `load_strict_model()`, and `run_cam_explanation()` drops `cam`, `tensor`, and `targets` after clearing gradients.
- **Single-Flight Concurrent Model Registry (`backend/ml/registry.py`, `backend/config.py`)**:
  - `ModelRegistry` coordinates concurrent cache misses per `(model_id, device)` key via `_inflight: dict[str, _InFlightLoad]` and `threading.Condition(self._lock)`. Only one thread invokes `_load_fresh_entry(...)` per key while peer threads wait outside the registry lock and share the resulting `LoadedModelEntry` (deduplicating CPU-fallback keys cleanly) or receive the propagated load exception so retries work immediately.
  - Strict capacity enforcement (`max_cached_models`) evicts idle LRU entries before loading, waits up to `cache_wait_timeout_seconds` (`RADILENS_CACHE_WAIT_TIMEOUT_SECONDS=30.0`) when all slots hold active leases before raising `CacheCapacityError`, protects active leases from eviction during `unload_model()` / `clear_cache()`, and trims deferred evictions on lease release.
