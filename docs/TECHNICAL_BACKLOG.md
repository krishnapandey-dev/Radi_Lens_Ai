# RadiLens V2 — Consolidated Technical Backlog

This document tracks all engineering infrastructure (`INF-*`) and scientific (`SCI-*`) backlog items identified across Phase 1.1 and Phase 1.2 audits.

---

## Phase 1.1 — Infrastructure, Security & Resource Management

### INF-001 — Chest X-ray Content Identification
- **Priority**: `HIGH`
- **Status**: `PARTIALLY FIXED` *(Backlog Batch 1.1.C)*
- **Affected Files**: `backend/ml/content_verifier.py`, `backend/ml/suitability.py`, `backend/config.py`, `backend/schemas.py`, `.env.example`, `tests/test_backlog_1_1_c_content_verifier.py`
- **Root Cause**: Technical quality checks alone (intensity range, contrast, exposure, clipping, RGB spread) cannot separate genuine frontal chest radiographs from unsupported lateral chest views, non-chest X-rays, or unrelated grayscale images.
- **Selected Verification Method, Source & License**:
  - **Verifier**: `TorchXRayVisionViewVerifier` (`backend/ml/content_verifier.py`) integrated via `RadiographContentVerifier` inside `ChestXRaySuitabilityAssessor`.
  - **Pretrained Model**: `torchxrayvision.baseline_models.xinario.ViewModel` (`xinario_chestViewSplit_resnet-50.pt`, ResNet-50, `97.8 MB` cached outside Git in `~/.torchxrayvision/models_data/`, zero additional Python dependencies beyond `torchxrayvision==1.5.7`).
  - **Source & License**: `https://github.com/mlmed/torchxrayvision` (`xinario/chestViewSplit`, **Apache-2.0** license).
  - **Runtime Behavior**: Thread-safe lazy CPU initialization (`RLock`), reusable `eval()` instance, XRV preprocessing (`[-1024, 1024]` grayscale normalization, `XRayCenterCrop`, `224×224` bilinear resize) operating on the `<=1024 px` bounded assessment image, explicit provenance (`verifier_model_version`, `verifier_weight_source`, `verifier_license`, `verifier_scores`), and fail-closed `UNCERTAIN` return (`VERIFIER_UNAVAILABLE_FAIL_CLOSED`) on missing weights or runtime errors.
- **Decision Logic**:
  - Color photographs and defective/blank/clipped inputs are deterministically `REJECTED` by pre-verifier technical checks.
  - `REJECTED` when uncalibrated `lateral_score >= verifier_lateral_rejection_threshold` (default `0.90`).
  - `ACCEPTED` only if server config explicitly sets `verifier_allow_auto_accept=True` (default `False`!) **and** `frontal_score >= verifier_frontal_acceptance_threshold` (default `0.95`).
  - Otherwise `UNCERTAIN`: blocked by default (`allow_uncertain_inputs=False`), permitted only under explicit server-side research configuration (`allow_uncertain_inputs=True`), with request-level override fields rejected.
- **Evaluation Results (`N=17` Documented Public Convenience Cohort, Cached Outside Git)**:
  - **Frontal CXR (`4` samples: `mlmed/torchxrayvision/tests` `00000001_000.png`, `00027426_000.png`, `16747_3_1.jpg`, `covid-19-pneumonia-58-prior.jpg`)**: Uncalibrated `frontal_score = 0.9979–0.9999` (`lateral_score <= 0.0021`). Under default safe gating (`verifier_allow_auto_accept=False`): `4/4 UNCERTAIN` (intentionally blocked from ordinary inference; `0/4` falsely rejected as lateral). Under `verifier_allow_auto_accept=True` ablation: `4/4 ACCEPTED` (`0/4` false rejections).
  - **Lateral CXR (`3` samples: Wikimedia Commons `Normal_lateral_chest_radiograph_(X-ray).jpg` CC0, `Chest_Xray_Lateral_3-8-2010.png` CC0, `Normal_lateral_chest_x-ray.jpg` CC-BY-3.0)**: Uncalibrated `lateral_score = 0.9976–1.0000`. **`3/3 REJECTED`** (`0/3` false acceptances).
  - **Non-chest X-rays (`3` samples: Wikimedia Commons hand/ankle/knee X-rays, CC0)**: Uncalibrated `lateral_score = 0.9396–0.9797`. **`3/3 REJECTED`** (`0/3` false acceptances).
  - **Ordinary Color Photos (`3` samples: `skimage.data` astronaut, cat, coffee, BSD/CC0)**: **`3/3 REJECTED`** by pre-verifier RGB chroma spread (`0/3` false acceptances).
  - **Unrelated Grayscale Photos (`4` samples: `skimage.data` camera, coins, grayscale astronaut, grayscale cat)**: `3/4 REJECTED` (`sk_camera` `0.9910`, `sk_coins` `0.9934`, `sk_cat_gray` `0.9235`), `1/4 UNCERTAIN` (`sk_astronaut_gray` `frontal=0.1839, lateral=0.8161`, blocked `permitted_to_proceed=False`) — **`0/4` false acceptances** under both configs.
- **Remaining Limitations (Why INF-001 Remains `PARTIALLY FIXED`)**:
  - `xinario.ViewModel` is a closed-set 2-class `(Frontal, Lateral)` chest X-ray view classifier with **no** explicit non-chest-radiograph or natural-photograph class; non-chest radiographs (e.g., AP abdomen/pelvis) or out-of-distribution grayscale images outside this small `N=17` sample could still receive a high `Frontal` score.
  - Softmax scores are uncalibrated (`calibration` not established), and `N=17` is a small convenience evaluation cohort that cannot prove broad generalization or clinical suitability.
  - Therefore **automatic acceptance remains disabled by default (`verifier_allow_auto_accept=False`)** until a validated multi-domain chest-vs-non-chest radiograph discriminator is integrated and benchmarked on a larger labeled cohort.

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
- **Status**: `RESOLVED` *(Backlog Batch 1.2.A)*
- **Affected Files**: `backend/ml/explainability/lime_explainer.py`, `tests/test_backlog_1_2_a_preprocessing_and_xai.py`
- **Root Cause**: `lime.lime_image.LimeImageExplainer.data_labels` indexes perturbation features `0..n_features-1` against `segments == z`, so `SegmentationAlgorithm("slic", start_label=1)` skipped perturbing the last superpixel while treating non-existent segment `0` as an unused feature, and any non-contiguous SLIC label would cause feature-to-region drift.
- **Implemented Resolution**:
  - Updated `explain_lime()` to configure `SegmentationAlgorithm("slic", ..., start_label=0)` wrapped with contiguous zero-based normalization (`np.unique(raw_segments, return_inverse=True)`) so superpixels are always `0..K-1`.
  - Validated contiguous zero-based segments and `0 <= seg_id < K` feature bounds for every `(seg_id, weight)` entry, recorded `start_label=0` and `num_actual_superpixels` in `configuration`, and appended an explicit limitation note when `< 2` superpixels exist.
- **Verification**: `test_sci001_lime_zero_based_contiguous_first_and_last_superpixels` and `test_sci001_lime_single_superpixel_uniform_image_handled_explicitly` confirm both first (`0`) and last (`K-1`) superpixels are toggled and attributed with expected signed weights, and `<2`-superpixel edge cases execute explicitly.

### SCI-002 — Unrestricted Preprocessing Overrides
- **Priority**: `MEDIUM`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.A)*
- **Affected Files**: `backend/schemas.py`, `backend/config.py`, `backend/ml/security.py`, `backend/ml/preprocessing.py`, `backend/ml/pipeline.py`, `.env.example`, `tests/test_backlog_1_2_a_preprocessing_and_xai.py`
- **Root Cause**: `AnalysisRequest.preprocessing_override` allowed untrusted callers to bypass server authorization, set arbitrary `input_size`, non-positive/non-finite `normalize_std`/`normalize_mean`, or forge `provenance="verified_from_training"`.
- **Implemented Resolution**:
  - Added server-side flag `EngineConfig.allow_preprocessing_override` (`RADILENS_ALLOW_PREPROCESSING_OVERRIDE=false` default) enforced in `validate_request_budget()` before model loading and defense-in-depth in `RadiLensPipeline._execute_single_model()`.
  - Added schema and helper validators (`PreprocessingSpec`, `AnalysisRequest`, `validate_preprocessing_spec()`) requiring finite means, finite `std > 0`, positive supported dimensions matching the target model (`(224, 224)`), valid center-crop bounds (`<= 256`), and rejecting caller-assigned `verified_from_training` provenance; authorized overrides record `provenance="research_override"` across predictions and XAI metadata.
- **Verification**: `tests/test_backlog_1_2_a_preprocessing_and_xai.py` confirms unauthorized overrides fail in `request_validation` before `acquire_model`, invalid std/mean/dimensions/provenance are rejected, and authorized overrides execute and record `research_override` provenance accurately.

### SCI-003 — Geometric Rounding Mismatch
- **Priority**: `LOW`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.A)*
- **Affected Files**: `backend/ml/geometry.py`, `backend/ml/preprocessing.py`, `tests/test_backlog_1_2_a_preprocessing_and_xai.py`
- **Root Cause**: `compute_spatial_transform()` rounded resized dimensions via Python `round(...)` independently from `torchvision.transforms.Resize(256)` (`int(short_edge * long / short)`), producing 1-pixel resize mismatches on irregular aspect ratios such as `303×200`.
- **Implemented Resolution**:
  - Extracted `resolve_forward_geometry()` in `geometry.py` calling `TF._compute_resized_output_size` and exact `TF.center_crop` coordinates as the single source of truth, wired directly into `prepare_classifier_inputs()` via `TF.resize` and `TF.crop`, and explicitly rejecting invalid dimensions or center-crop targets `> 256`.
- **Verification**: Parametrized tests (`303×200`, `200×303`, `320×240`, `400×200`) confirm bit-exact tensor parity with Torchvision (`atol=1e-6`), landmark round-trip recovery (`<= 2.0 px`), exact cropped `observed_mask` / `NaN` boundaries, and `ValueError` on unsupported geometry.
- **Remaining Limitations**: Inverse mapping into integer pixel coordinates preserves discrete nearest-integer pixel grid alignment via half-up rounding in `inverse_map_to_original` rather than sub-pixel `warpAffine` resampling, and `_compute_resized_output_size` relies on `torchvision`'s installed functional helper (tested against `torchvision==0.29.2`).

### SCI-004 — Artifact-Dependent Attribution Proxy
- **Priority**: `MEDIUM`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.B)*
- **Affected Files**: `backend/ml/pipeline.py`, `backend/ml/explainability/__init__.py`, `backend/ml/explainability/gradcam.py`, `backend/ml/explainability/gradcam_plus.py`, `backend/ml/explainability/lime_explainer.py`, `backend/ml/explainability/shap_explainer.py`, `tests/test_backlog_1_2_b_attribution_and_memory.py`
- **Root Cause**: `RadiLensPipeline._execute_single_model()` loaded `raw_map_classifier_space` via `np.load(exp.raw_artifact_path)`, so `save_artifacts=False` or artifact-persistence `OSError` silently skipped `attribution_proxy` despite `compute_attribution_proxy=True`.
- **Implemented Resolution**:
  - Added optional internal `raw_map_sink` parameter across `finalize_explanation()` and all four XAI entrypoints so `RadiLensPipeline` captures the `224×224` classifier-space map directly in memory without reading or writing `.npz` artifacts, clearing all references immediately after Stage 6 proxy evaluation.
  - Added `"attribution_proxy"` to `operations_summary` and explicit warning messages when `compute_attribution_proxy=True` cannot execute (missing lung segmentation or no successful XAI output) instead of silent omission.
- **Verification**: `tests/test_backlog_1_2_b_attribution_and_memory.py` proves `save_artifacts=False` (asserting `np.load` uncalled) and simulated artifact-write `OSError` both yield identical `AttributionCoverageProxyResult` to `save_artifacts=True`, and unavailable proxies emit explicit `skipped` + `warnings` entries.
- **Remaining Limitations**: As an experimental research proxy, attribution coverage evaluates only the first successful `(model, XAI)` pair using the full-resolution lung mask (`SCI-007` and `SCI-008` remain `OPEN`).

### SCI-005 — Incomplete Candidate-Mask Validation
- **Priority**: `MEDIUM`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.B)*
- **Affected Files**: `backend/ml/severity.py`, `backend/ml/pipeline.py`, `tests/test_backlog_1_2_b_attribution_and_memory.py`
- **Root Cause**: `ExperimentalAffectedAreaAssessor.evaluate()` checked 2D shape and finiteness only, accepting probabilistic/multi-level candidate values via `> 0`, synthesizing `"caller_supplied_mask"` when `candidate_mask_source` was empty/omitted, and lacking coordinate-frame validation.
- **Implemented Resolution**:
  - Added `_validate_binary_2d_mask()` requiring both lung and candidate masks to be 2D, finite, and strictly binary (`bool` or numeric `{0, 1}`), rejecting probabilistic floats (`0.7`), `{0, 255}`/`{0, 2}`, non-finite, or non-2D arrays with structured `SeverityResult(status="failed")`.
  - Required non-empty `candidate_mask_source` provenance and enforced `candidate_coordinate_frame == lung_coordinate_frame` (`"original_normalized_image"` in `RadiLensPipeline.analyze()`), while explicitly documenting that matching dimensions alone do not prove physical co-registration.
- **Verification**: `tests/test_backlog_1_2_b_attribution_and_memory.py` verifies rejection of probabilistic, multi-level `{0, 255}`, `NaN`, 3D, mismatched-shape, missing-provenance, and coordinate-frame-mismatched masks, plus exact `25.0%` overlap across `bool`, `uint8 {0, 1}`, and `float32 {0.0, 1.0}` valid masks.
- **Remaining Limitations**: When callers pass `candidate_coordinate_frame=None`, shape equality with the lung mask is checked alongside `candidate_mask_source`, so geometric co-registration still depends on caller-supplied alignment (`rale_inspired_score_out_of_16` remains `None`).

### SCI-006 — Full-Resolution XAI Memory Overhead
- **Priority**: `MEDIUM`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.B)*
- **Affected Files**: `backend/ml/explainability/__init__.py`, `backend/ml/geometry.py`, `backend/config.py`, `.env.example`, `tests/test_backlog_1_2_b_attribution_and_memory.py`
- **Root Cause**: `finalize_explanation()` projected classifier maps to full original resolution even when `save_artifacts=False`, and `render_signed_diverging_overlays()` allocated full-resolution float32 arrays simultaneously for heatmap, combined, positive, and negative overlays.
- **Implemented Resolution**:
  - Added `EngineConfig.max_xai_visualization_edge` (`RADILENS_MAX_XAI_VIZ_EDGE=1024` default), `compute_bounded_dimensions()`, and `inverse_map_to_target_resolution()` so classifier maps project directly into bounded visualization coordinates (`<=1024 px` preserving aspect ratio without upscaling) and PIL inputs resize prior to NumPy float allocation.
  - Added `_iter_signed_diverging_overlays()` to generate and save signed overlays sequentially while freeing temporary float32 buffers immediately, skipped visualization inverse mapping completely when `save_artifacts=False`, recorded explicit visualization coordinate-frame metadata in `ExplanationResult.configuration` and `.npz`, and kept `attribution_proxy` / `affected_lung_percentage` computed on full-resolution masks independently of visualization bounds.
- **Verification**: `tests/test_backlog_1_2_b_attribution_and_memory.py` confirms `2048×1536` signed artifact generation resizes `cv2.resize` targets only to `(1024, 768)` without allocating `(1536, 2048)` visualization arrays, `save_artifacts=False` triggers zero visualization resizes, `320×240` retains original `(320, 240)` coordinates/artifacts, and full-res `attribution_proxy` computes independently.
- **Remaining Limitations**: No full-system `4096×4096+` process RSS benchmark was executed in Phase 1.2.B (verified via bounded array/image dimensions and skipped allocations per lightweight verification scope), and upstream `validate_and_load_image` still holds the validated original `RGB` `Image.Image` in memory during a request.

### SCI-007 — Inadequate Explanation Fidelity Testing
- **Priority**: `MEDIUM`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.C)*
- **Affected Files**: `backend/ml/explainability/evaluation.py`, `backend/ml/explainability/__init__.py`, `tests/test_backlog_1_2_c_evaluation_and_manifest.py`
- **Root Cause**: `evaluate_perturbation_sensitivity()` compared only scalar `mean_abs_score` (blind to spatial shifts or sign inversions with identical average magnitude), and `evaluate_deletion_curve()` lacked a seeded random-deletion comparison baseline.
- **Implemented Resolution**:
  - Added `compare_spatial_attributions()` computing signed cosine similarity, symmetric normalized absolute difference (`sum(|a - b|) / (sum(|a|) + sum(|b|))`), mean/max abs difference, and explicit zero/constant/dimension/non-finite handling.
  - Added contextvar `capture_raw_attribution_maps()` in `__init__.py` so `evaluate_perturbation_sensitivity()` evaluates aligned classifier-space maps directly in memory without saving or reloading `.npz` artifacts and verifies matching model, class, and preprocessing provenance.
  - Updated `evaluate_deletion_curve(..., seed=42)` to compare top-k attribution deletion against a fixed-seed random-deletion baseline (`auc_delta_vs_random`, `random_baseline_probabilities`, `random_baseline_deletion_auc`) while preserving LIME surrogate fidelity and SHAP additivity diagnostics.
- **Verification**: `tests/test_backlog_1_2_c_evaluation_and_manifest.py` (`15 passed` targeted run with `test_scientific_xai_and_geometry.py`) verifies identical-map similarity (`1.0`/`0.0`), spatial/sign discrimination across equal-`mean_abs` maps, degenerate zero/constant/non-finite/mismatched-shape handling, in-memory perturbation capture (`save_artifacts=False`), and deterministic seeded random-baseline deletion curves.
- **Remaining Limitations**: Sensitivity and deletion checks remain technical explanation-stability diagnostics using synthetic Gaussian noise and `0`-masking baselines; they do not establish clinical lesion faithfulness.

### SCI-008 — Public Evaluation Reliability
- **Priority**: `LOW`
- **Status**: `RESOLVED` *(Backlog Batch 1.2.C)*
- **Affected Files**: `scripts/evaluate_public_sample.py`, `tests/test_backlog_1_2_c_evaluation_and_manifest.py` *(local gitignored manifest at `data/public_eval/manifest.json`)*
- **Root Cause**: `scripts/evaluate_public_sample.py` scanned `data/public_eval/` with filename-based conditionals (`{"00000001_000.png", "covid-19-pneumonia-58-prior.jpg"}`), omitted checksum/provenance/overlap verification, and exited `0` even when `data/public_eval` was missing or analyses/artifacts failed.
- **Implemented Resolution**:
  - Defined strict Pydantic v2 manifest schemas (`PublicEvalManifest`, `ManifestImageEntry`) capturing dataset source, license, relative image paths, SHA-256 digests, reference labels (`null` when unverified), view types, training-overlap disclosures, and per-image requested pipeline/XAI settings.
  - Added `validate_manifest_and_files()` pre-inference checks and strict exit codes (`0` all required analyses/combinations/artifacts succeeded; `1` any analysis, model, XAI combination, or requested artifact failed/missing; `2` missing/invalid manifest, unsafe path, checksum mismatch, or invalid configuration) plus comprehensive summary counts and explicit limitations.
  - Reused the existing 4 public images in `data/public_eval/` with verified SHA-256 checksums in local gitignored `data/public_eval/manifest.json`.
- **Verification**: Validated `data/public_eval/manifest.json` integrity (`4` images verified) and executed `tests/test_backlog_1_2_c_evaluation_and_manifest.py` proving exit code `2` on missing/corrupt/mismatched/traversal manifests, exit code `1` on individual analysis or missing-artifact failures, and exit code `0` with exact counts on valid mock evaluation.
- **Remaining Limitations**: The local `data/public_eval/` cohort remains a 4-image de-identified convenience integration sample lacking lung ground-truth masks and verified reference labels for `3/4` images; large clinical cohort evaluation remains outside V2 software phase scope.


## Final controlled-research consolidation

- INF-001 remains PARTIALLY FIXED for autonomous identity verification, which is deferred. RadiLens is scoped to trusted, human-confirmed frontal chest radiographs for research. View-only automatic acceptance is disabled regardless of the legacy config setting. Missing/invalid verifier outputs and rejection block inference. A trusted caller must confirm the exact input via the per-call `trusted_reviewed_input` argument, in addition to server-controlled uncertain-input permission when required. Never map an upload request field to that trusted argument. Synthetic fixtures are offline only. All pipeline results remain research outputs.
- MobileNet pilot (773 train, 311 validation, 544 untouched test): validation balanced accuracy 80.88%; combined exploratory grid best minimum-false-accept operating point 50/93 accepted frontal and 2/218 false accepts. The pilot is not authorized for ordinary inference; its checkpoint, dataset, cached features and scripts are preserved locally, outside the active model path. No independent validation or commercial-use authorization is claimed.
- SCI-005: candidate masks must explicitly declare `original_normalized_image`, match the lung mask frame and pass existing binary/shape/provenance validation.
- SCI-004: Quick-mode attribution proxy requests now fail request validation instead of silently skipping.
- SCI-008: manifest requests are preflighted; duplicate files/hashes, skipped required segmentation or proxy, unexpected analysis exceptions and missing requested artifacts prevent successful evaluation. Real `local://` artifact references are resolved within the configured output directory. The public evaluation CLI requires a trusted operator confirmation for uncertain-input research execution.
- Verification: local focused tests are required before commit. Autonomous identity verification, lesion segmentation, clinical severity and independent clinical validation remain deferred.
