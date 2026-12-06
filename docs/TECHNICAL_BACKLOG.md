# RadiLens V2 — Consolidated Technical Backlog

This document tracks all engineering infrastructure (`INF-*`) and scientific (`SCI-*`) backlog items identified across Phase 1.1 and Phase 1.2 audits.

---

## Phase 1.1 — Infrastructure, Security & Resource Management

### INF-001 — Chest X-ray Content Identification
- **Priority**: `HIGH`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/suitability.py`, `backend/ml/pipeline.py`, `backend/schemas.py`
- **Root Cause**: Technical quality checks (intensity range, contrast, exposure, clipping, RGB channel spread) cannot reliably distinguish genuine frontal chest radiographs from unrelated grayscale images. `ConservativeUnverifiedChecker` returns `UNCERTAIN` for quality-passing grayscale inputs.
- **Required Future Correction**:
  - Integrate an appropriately licensed pretrained radiograph / frontal-view identification method.
  - Evaluate frontal-view accuracy, false acceptance rate, and false rejection rate on a documented cohort.
  - Preserve conservative default gating (`allow_uncertain_inputs=False`) until verified.
- **Acceptance Criteria**: Verified radiograph validator separates chest X-rays from non-chest grayscale images with documented benchmarks and zero bypass paths.

### INF-002 — Incomplete Model Reference Release
- **Priority**: `MEDIUM`
- **Status**: `RESOLVED` *(Backlog Batch 1.1.A)*
- **Affected Files**: `backend/ml/pipeline.py`, `backend/ml/registry.py`, `backend/ml/checkpoint_loader.py`, `backend/ml/explainability/__init__.py`, `tests/test_backlog_1_1_a_lifecycle_and_cache.py`
- **Root Cause**: Loop-scoped `entry` references in `RadiLensPipeline.analyze()`, exception traceback frame locals, and loader/XAI temporary tensor references (`raw_obj`, `state_dict`, `cam`/`tensor`/`targets`) could retain the previous classifier until the next checkpoint load completed.
- **Implemented Resolution**:
  - Extracted `RadiLensPipeline._execute_single_model(...)` into an isolated stack frame with explicit reference clearing (`entry = None`, `tensor = None`, `rgb_224 = None` in `finally`) and explicit uncached `gc.collect()` between models.
  - Released `raw_obj` immediately in `inspect_checkpoint(...)`, `state_dict` immediately after `load_strict_model(...)`, and `cam`, `tensor`, `targets` immediately inside `run_cam_explanation(...)`, plus cleared local `entry = None` on `ModelRegistry.acquire_model(...)` exit.
  - Verified with `weakref.ref` object-lifetime tests across success, Grad-CAM/LIME XAI, classification failure, XAI failure, repeated runs, and real checkpoint integration in `tests/test_backlog_1_1_a_lifecycle_and_cache.py`.
- **Verification**: `weakref` tests confirm every previous uncached `LoadedModelEntry` and `nn.Module` is collected (`ref() is None`) before the next checkpoint load begins; transition RSS and allocator caching behavior documented in `docs/BACKLOG_1_1_A_REPORT.md` and `docs/BENCHMARKS.md`.

### INF-003 — Concurrent Cache Management
- **Priority**: `HIGH`
- **Status**: `RESOLVED` *(Backlog Batch 1.1.A)*
- **Affected Files**: `backend/ml/registry.py`, `backend/config.py`, `.env.example`, `tests/test_backlog_1_1_a_lifecycle_and_cache.py`
- **Root Cause**: Releasing `self._lock` prior to `_load_fresh_entry()` let concurrent misses load the same checkpoint multiple times; active leases blocked LRU eviction without bounded waiting/rejection or post-lease capacity trimming.
- **Implemented Resolution**:
  - Added single-flight per-key coordination (`_inflight: dict[str, _InFlightLoad]` + `threading.Condition(self._lock)`) so concurrent misses for the same `(model_id, device)` execute `_load_fresh_entry(...)` exactly once, share the loaded entry (including CPU-fallback `actual_key` deduplication), and propagate failures while clearing in-flight state for retry.
  - Added bounded slot waiting (`EngineConfig.cache_wait_timeout_seconds`, `RADILENS_CACHE_WAIT_TIMEOUT_SECONDS=30.0`) raising `CacheCapacityError` when active leases exhaust `max_cached_models`, active lease eviction protection, and `_evict_lru_if_needed()` + `notify_all()` on lease exit.
  - Verified with multi-threaded barrier/event tests in `tests/test_backlog_1_1_a_lifecycle_and_cache.py` and 6-thread benchmark in `scripts/benchmark.py`.
- **Verification**: Concurrent misses execute 1 checkpoint load, failed loads allow clean retries, `len(cached_model_ids()) <= max_cached_models` holds under concurrency, active leases are never evicted, and 6-thread Grad-CAM execution runs deadlock-free.

### INF-004 — Incomplete Exception Isolation
- **Priority**: `HIGH`
- **Status**: `RESOLVED` *(Backlog Batch 1.1.B)*
- **Affected Files**: `backend/ml/pipeline.py`, `tests/test_backlog_1_1_b_isolation_and_memory.py`
- **Root Cause**: Unexpected exceptions raised inside `suitability_assessor.assess(...)`, `compute_attribution_coverage_proxy(...)`, or `severity_assessor.evaluate(...)` were not wrapped by dedicated stage `try/except` boundaries in `RadiLensPipeline.analyze(...)`.
- **Implemented Resolution**:
  - Wrapped `suitability_assessor.assess(...)` in a dedicated `try/except` block returning a structured failed `AnalysisResponse` (`SuitabilityResult` with `REJECTED` / `permitted_to_proceed=False` / `SUITABILITY_ASSESSMENT_ERROR`), sanitized error logging via `sanitize_error_message(...)`, accurate `operations_summary` (`failed` / `skipped`), and immediate short-circuit blocking segmentation, classification, XAI, and severity.
  - Wrapped `compute_attribution_coverage_proxy(...)` and `severity_assessor.evaluate(...)` in separate stage `try/except` boundaries so proxy failures log sanitized errors/warnings and proceed cleanly without discarding independent severity, prediction, or XAI results, and severity exceptions return `SeverityResult(status="failed")` while preserving successful predictions/XAI as `partial_success`.
- **Verification**: Fault-injection tests in `tests/test_backlog_1_1_b_isolation_and_memory.py` (`17 passed` targeted run with existing suitability, severity, and reliability suites) confirm structured failure on suitability errors (with `acquire_model` / `segment` uncalled) and `partial_success` with preserved predictions/XAI on severity and proxy errors.
- **Remaining Limitations**: Stage boundaries isolate standard `Exception` subclasses inside `RadiLensPipeline.analyze(...)`; OS/interpreter-level crashes remain outside application catching, and request-level pre-decode rejection paths still follow existing outer validation handling.

### INF-005 — Large-Image Memory Overhead
- **Priority**: `HIGH`
- **Status**: `RESOLVED` *(Backlog Batch 1.1.B)*
- **Affected Files**: `backend/ml/suitability.py`, `backend/schemas.py`, `tests/test_backlog_1_1_b_isolation_and_memory.py`
- **Root Cause**: `ChestXRaySuitabilityAssessor._compute_metrics` materialized full-resolution float32 RGB and grayscale arrays, allocating excessive transient memory for permitted images near `40 MP`.
- **Implemented Resolution**:
  - Added `_prepare_assessment_image(..., max_edge=1024)` to create a temporary bilinear-downsampled assessment copy only when `max(width, height) > 1024`, preserving aspect ratio, never upscaling smaller images, and leaving the original `Image.Image` untouched.
  - Updated `_compute_metrics(...)` to convert only the bounded-resolution image to `uint8` arrays (`max_c - min_c` with `max_c >= min_c` avoiding unsigned wraparound, using `float64` scalar reductions/percentiles) instead of full-resolution `float32` RGB/grayscale arrays.
  - Added `original_dimensions`, `assessment_dimensions`, and `downsampled_for_assessment` to `SuitabilityResult` and updated `DEFAULT_SUITABILITY_LIMITATIONS` to document that downsampled quality checks are approximate and do not verify radiograph identity.
- **Verification**: Targeted tests in `tests/test_backlog_1_1_b_isolation_and_memory.py` verify `4096×2048` inputs are resized to `1024×512` before `np.asarray` calls (only `uint8` `<=1024` arrays allocated), `320×240` inputs skip `Image.resize`, blank/color rejections and `UNCERTAIN` gating/research overrides hold identically, and end-to-end pipeline analysis retains original validated image dimensions (`2048×1536`).
- **Remaining Limitations**: Bilinear downsampling smooths single-pixel extrema slightly, so suitability metrics above `1024 px` are approximate heuristics and do not establish radiograph identity (`INF-001` remains `OPEN`). Full-resolution image decoding and downstream overlay memory on `40 MP` images remain governed by existing decode ceilings (`validation.py`) and `SCI-006`; full-image `4096×4096`/`8192×8192` RSS benchmarking was outside Phase 1.1.B's lightweight test scope.

---

## Phase 1.2 — Scientific Correctness & XAI Refinements

### SCI-001 — LIME Superpixel Indexing
- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/explainability/lime_explainer.py`
- **Root Cause**: `SegmentationAlgorithm("slic", start_label=1)` and `lime` segmentation behavior assume contiguous label mapping aligned with `local_exp`; unusual superpixel labelings or small/uniform images can yield sparse or mismatched segment coverage.
- **Required Future Correction**: Validate `explanation.segments` label consistency, handle edge cases with single-segment uniform regions, and document exact superpixel-to-weight mapping invariants.
- **Acceptance Criteria**: Unit tests verify exact mapping across degenerate/uniform and multi-region images with explicit handling when SLIC produces `<2` segments.

### SCI-002 — Unrestricted Preprocessing Overrides
- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/schemas.py`, `backend/ml/pipeline.py`, `backend/ml/preprocessing.py`
- **Root Cause**: `AnalysisRequest.preprocessing_override` permits callers to override `input_size`, `normalize_mean`, or `normalize_std` arbitrarily, potentially feeding mismatched input dimensions or invalid zero/negative std values to trained models.
- **Required Future Correction**: Constrain `PreprocessingSpec` overrides (`std > 0`, supported `input_size` matching model architecture, server-side flag controlling whether overrides are permitted).
- **Acceptance Criteria**: Invalid std (`<=0`), mismatched `input_size`, or unauthorized overrides are rejected at request validation time.

### SCI-003 — Geometric Rounding Mismatch
- **Priority**: `LOW`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/geometry.py`
- **Root Cause**: `compute_spatial_transform` rounds `resized_width/height` and `crop_top/left` independently from `inverse_map_to_original` pixel rounding (`floor(x + 0.5)`), creating up to ±1 px boundary discrepancy on odd aspect ratios.
- **Required Future Correction**: Align exact sub-pixel affine resampling (`cv2.warpAffine` / exact scale+offset) or unify integer pixel grid rounding between forward crop and inverse projection.
- **Acceptance Criteria**: Forward-inverse landmark round-trip error is `<= 1.0 px` across arbitrary odd/even non-square dimensions.

### SCI-004 — Artifact-Dependent Attribution Proxy
- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/pipeline.py`, `backend/ml/severity.py`
- **Root Cause**: `pipeline.py` reads `raw_map_classifier_space` from `exp.raw_artifact_path` on disk, so setting `save_artifacts=False` (or an artifact write `OSError`) silently skips computing `attribution_proxy` even when `compute_attribution_proxy=True`.
- **Required Future Correction**: Pass the in-memory `raw_map` directly from the explanation stage when `compute_attribution_proxy=True` (without requiring disk round-trips or `save_artifacts=True`), then release it after proxy evaluation.
- **Acceptance Criteria**: `compute_attribution_proxy=True` produces identical `AttributionCoverageProxyResult` regardless of `save_artifacts=True/False`.

### SCI-005 — Incomplete Candidate-Mask Validation
- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/severity.py`, `backend/ml/pipeline.py`
- **Root Cause**: `ExperimentalAffectedAreaAssessor` checks 2D shape and finiteness of `candidate_region_mask`, but does not enforce strict binary `{0, 1}` values (accepting arbitrary positive floats/ints via `> 0`) or validate `candidate_mask_source` provenance.
- **Required Future Correction**: Validate binary/boolean mask encoding (`np.isin(cand, [0, 1])` or explicit threshold spec) and require non-empty `candidate_mask_source` metadata when a candidate mask is supplied.
- **Acceptance Criteria**: Non-binary or unattributed candidate masks are rejected with explicit structured errors.

### SCI-006 — Full-Resolution XAI Memory Overhead
- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/explainability/__init__.py`
- **Root Cause**: `render_signed_diverging_overlays` and `render_non_negative_overlays` allocate multiple full-resolution float32 `(H, W, 3)` arrays simultaneously when rendering combined, positive, and negative overlays on high-resolution inputs (e.g., `40 MP`).
- **Required Future Correction**: Cap or stream overlay rendering resolution / reuse intermediate buffers, and benchmark memory on `4096×4096+` radiographs.
- **Acceptance Criteria**: High-resolution signed XAI rendering completes within bounded transient RAM documented by benchmarks.

### SCI-007 — Inadequate Explanation Fidelity Testing
- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/explainability/evaluation.py`, `tests/`
- **Root Cause**: Current XAI tests check sanity, deterministic seeds, LIME $R^2$, and SHAP additivity, while `evaluate_perturbation_sensitivity` and `evaluate_deletion_curve` are only lightly exercised without quantitative sanity bounds across architectures.
- **Required Future Correction**: Expand evaluation tests across all 4 architectures (e.g., verifying deletion probability behavior vs random baseline and sensitivity bounds under controlled noise).
- **Acceptance Criteria**: Automated fidelity/sensitivity diagnostic suite covers all 4 models with documented baseline comparisons.

### SCI-008 — Public Evaluation Reliability
- **Priority**: `LOW`
- **Status**: `OPEN`
- **Affected Files**: `scripts/evaluate_public_sample.py`, `docs/PHASE_1_2_SCIENTIFIC_REPORT.md`
- **Root Cause**: Current real-image evaluation uses a 4-image convenience sample (`mlmed/torchxrayvision` test images) without ground-truth lung segmentation masks or a verified independent pneumonia test split.
- **Required Future Correction**: Obtain an appropriately licensed, non-overlapping public chest X-ray validation cohort with reference pneumonia labels and reference lung masks (e.g., Montgomery/Shenzhen lung masks for Dice/IoU, RSNA/ChestX-Det subsets).
- **Acceptance Criteria**: Quantitative Dice/IoU lung segmentation metrics and out-of-sample classification diagnostics are reported on a documented, non-overlapping public cohort.
