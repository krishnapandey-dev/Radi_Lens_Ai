# RadiLens V2 — Technical Backlog (Phase 1.1 Independent Audit)

This document preserves open infrastructure, security, and memory-management items identified during the Phase 1.1 audit. These items are **OPEN** and must be reviewed and resolved prior to public API deployment.

---

## INF-001 — Chest X-ray Content Identification

- **Priority**: `HIGH`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/suitability.py`, `backend/ml/pipeline.py`, `backend/schemas.py`
- **Description**: Current technical quality checks (intensity statistics, contrast, exposure, clipping, RGB channel divergence) cannot reliably distinguish genuine frontal chest radiographs from unrelated grayscale images (e.g., grayscale non-medical photos or non-chest X-rays). The default `ConservativeUnverifiedChecker` returns `UNCERTAIN` for all quality-passing grayscale inputs.
- **Required Future Correction**:
  - Evaluate and integrate an appropriately licensed pretrained radiograph / anatomical view identification method (not blind legacy CLIP restoration).
  - Evaluate frontal-view identification accuracy.
  - Measure false acceptance and false rejection rates on a documented test cohort.
  - Document validation evidence before enabling automatic `ACCEPTED` outcomes.
  - Preserve conservative default gating (`allow_uncertain_inputs=False`) until sufficient evidence exists.
- **Acceptance Criteria**: Verified radiograph classifier/validator separates chest X-rays from non-chest grayscale images with documented false-acceptance/rejection benchmarks and zero bypass paths.

---

## INF-002 — Incomplete Model Reference Release

- **Priority**: `MEDIUM`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/pipeline.py`, `backend/ml/registry.py`
- **Description**: In sequential comparative execution, the loop-scoped `entry` reference from `acquire_model(model_id)` (or transient state dicts during checkpoint loading) may remain alive briefly across loop boundary transitions until the next iteration reassigns or GC collects it.
- **Required Future Correction**:
  - Explicitly `del entry` (and intermediate loader references) before the next checkpoint load.
  - Add object-lifetime (`weakref`) regression tests confirming previous model objects are unreachable prior to loading the next classifier.
  - Verify actual process memory before and after release.
- **Acceptance Criteria**: `weakref` tests confirm prior model instances are collected before the next checkpoint loads in uncached mode, accompanied by RSS measurements.

---

## INF-003 — Concurrent Cache Management

- **Priority**: `HIGH`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/registry.py`, `backend/ml/checkpoint_loader.py`
- **Description**: Under concurrent requests (`get_model` / `acquire_model`), two threads requesting the same uncached `model_id` simultaneously can both execute `_load_fresh_entry` outside the lock, causing duplicate checkpoint disk reads and transient memory spikes. Additionally, when active leases block LRU eviction, `_cache` can temporarily exceed `max_cached_models` until leases exit without an enforced post-lease capacity trim.
- **Required Future Correction**:
  - Implement per-key single-flight checkpoint loading (wait on in-flight load rather than loading twice).
  - Enforce `_evict_lru_if_needed()` upon lease release so cache capacity returns to `max_cached_models`.
  - Add multi-threaded concurrency tests verifying single load per `model_id` and post-lease capacity enforcement while preserving active execution leases.
- **Acceptance Criteria**: Concurrent misses for the same `model_id` trigger exactly one checkpoint load, and cache size returns to `<= max_cached_models` immediately after active leases exit.

---

## INF-004 — Incomplete Exception Isolation

- **Priority**: `HIGH`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/pipeline.py`, `backend/ml/suitability.py`, `backend/ml/severity.py`
- **Description**: Unexpected exceptions raised inside `suitability_assessor.assess(...)` or `severity_assessor.evaluate(...)` are not wrapped by stage-local `try/except` boundaries inside `RadiLensPipeline.analyze(...)`, allowing unhandled exceptions to escape rather than returning structured failed/partial `AnalysisResponse` states.
- **Required Future Correction**:
  - Wrap `suitability_assessor.assess(...)` and `severity_assessor.evaluate(...)` in dedicated stage exception boundaries.
  - Return structured failure states (`SuitabilityOutcome.REJECTED` / `status="failed"` for required suitability gate; `SeverityResult(status="failed")` preserving independent predictions for optional severity).
  - Add fault-injection regression tests covering both stages.
- **Acceptance Criteria**: Fault injection in suitability returns structured `AnalysisResponse(status="failed")`; fault injection in severity preserves valid predictions/explanations with `status="partial_success"` and `severity.status="failed"`.

---

## INF-005 — Large-Image Memory Overhead

- **Priority**: `HIGH`
- **Status**: `OPEN`
- **Affected Files**: `backend/ml/suitability.py`, `backend/ml/validation.py`, `backend/config.py`
- **Description**: `ChestXRaySuitabilityAssessor._compute_metrics` converts the full-resolution decoded image into float32 RGB and grayscale arrays (`(H, W, 3)` float32), which for large permitted images (up to `40 MP` / `8192×8192`) can allocate hundreds of MB of transient arrays.
- **Required Future Correction**:
  - Downsample or bound resolution for technical quality metric computation (e.g., thumbnail/stride capping) and avoid unnecessary full-resolution float32 RGB copies.
  - Benchmark peak RSS on large permitted images (e.g., `4096×4096` / `8192×8192`).
  - Reassess `max_image_pixels` / `max_image_bytes` limits against constrained cloud worker RAM budgets.
- **Acceptance Criteria**: Suitability assessment operates within bounded transient memory on `40 MP` images and cloud memory limits are documented from benchmarks.
