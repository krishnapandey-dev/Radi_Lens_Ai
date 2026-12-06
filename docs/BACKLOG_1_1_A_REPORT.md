# RadiLens V2 — Backlog Resolution Phase 1.1.A Implementation Report

## 1. Scope & Baseline

- **Repository**: `https://github.com/krishnapandey-dev/Radi_Lens_Ai` (`main` branch)
- **Baseline Commit**: `60b791de43b04a445516da1e7a7b5e86f4f2e212`
- **Legacy Branch Preserved**: `origin/v1-backup` (`325c90e274b7f16a24c67040ec7450cb3909e5a4`)
- **Resolved Backlog Scope**: Exclusively **INF-002** (Incomplete Model Reference Release) and **INF-003** (Concurrent Cache Management).
- **Explicitly Unchanged**:
  - `models/*.pth` checkpoints (unmodified; SHA-256 verified before and after)
  - `frontend/*.html` (`index.html`, `patient-records.html`, `analytics.html` unmodified)
  - Historical reports (`docs/PHASE_1_REPORT.md`, `docs/PHASE_1_1_AUDIT_REPORT.md`, `docs/PHASE_1_2_SCIENTIFIC_REPORT.md`)
  - Remaining 11 backlog items (`INF-001`, `INF-004`, `INF-005`, `SCI-001`..`SCI-008`) remain `OPEN` in `docs/TECHNICAL_BACKLOG.md`.

---

## 2. Root-Cause Fixes Implemented

### 2.1 INF-002 — Incomplete Model Reference Release

- **Stack-Frame Isolation in Pipeline (`backend/ml/pipeline.py`)**:
  - Moved per-model execution out of the `for model_id in requested_models:` loop in `RadiLensPipeline.analyze()` into an isolated helper method, `_execute_single_model(...)`.
  - In Python, loop-local `with self.registry.acquire_model(...) as entry:` variables and caught exception traceback frames inside an outer loop remain alive until the next loop iteration overwrites them or execution exits the enclosing function.
  - `_execute_single_model(...)` returns only primitive/Pydantic outputs (`ModelPrediction`, `ExplanationResult` list, optional `proxy_candidate` numpy/transform tuple, string logs) and explicitly clears `entry = None`, `tensor = None`, `rgb_224 = None` inside `finally:` before destroying its frame. `analyze()` runs `gc.collect()` right after each uncached model iteration.
- **Loader & XAI Temporary Release (`backend/ml/checkpoint_loader.py`, `backend/ml/registry.py`, `backend/ml/explainability/__init__.py`)**:
  - `inspect_checkpoint(...)` executes `del raw_obj` immediately after extracting `metadata` and `state_dict`.
  - `ModelRegistry._load_fresh_entry(...)` executes `del state_dict` immediately after `load_strict_model(...)`, and `ModelRegistry.acquire_model(...)` clears `entry = None` on context exit.
  - `run_cam_explanation(...)` executes `del cam, tensor, targets` immediately after `entry.model.zero_grad(set_to_none=True)`.

### 2.2 INF-003 — Concurrent Cache Management

- **Single-Flight Concurrent Loading (`backend/ml/registry.py`)**:
  - Coordinated `ModelRegistry._acquire_cached_entry(...)` with `self._cond = Condition(self._lock)` and `_inflight: dict[str, _InFlightLoad]` (`threading.Event`).
  - When multiple threads miss the cache concurrently for the same `(model_id, device)` key, one leader thread registers `_InFlightLoad` and executes `_load_fresh_entry(...)` outside the registry lock while peer threads wait outside the lock on `inflight.event.wait()`.
  - Upon leader completion, waiting threads receive the shared `LoadedModelEntry`. If runtime device fallback occurs (e.g., `mps` falling back to `cpu` when `model:cpu` is already cached), `_acquire_cached_entry` deduplicates against `self._cache[actual_key]` without inserting duplicate entries or exceeding `max_cached_models`.
  - If loading raises an exception, `_acquire_cached_entry` removes the key from `_inflight`, records `error`, signals `event.set()`, wakes condition waiters via `notify_all()`, propagates the error to all joined callers, and leaves the key retryable for subsequent requests.
- **Strict Capacity Enforcement & Active Lease Protection (`backend/ml/registry.py`, `backend/config.py`, `.env.example`)**:
  - Added `EngineConfig.cache_wait_timeout_seconds` (env `RADILENS_CACHE_WAIT_TIMEOUT_SECONDS`, default `30.0`, validated `>= 0.0`) and `CacheCapacityError(RuntimeError)`.
  - `_reserve_slot_or_wait(cache_key, deadline)` evicts idle LRU entries before loading and waits boundedly if all `max_cached_models` slots are pinned by active leases or in-flight loads, waking immediately if `cache_key` becomes cached or in-flight while waiting, or raising `CacheCapacityError` cleanly on timeout without evicting active leases.
  - `_release_lease(...)` decrements active leases, honors any deferred `unload_model()` / `clear_cache()` evictions, trims excess idle entries via `_evict_lru_if_needed()`, and calls `notify_all()` to wake blocked waiters.

---

## 3. Lifecycle & Concurrency Test Verification

Executed in `.venv` (`Python 3.11.15`, `PyTorch 2.15.0`, `CPU`, Apple M1 `8 GB RAM`):

| Check / Suite | Command | Result |
| :--- | :--- | :--- |
| Dependency consistency | `python -m pip check` | `No broken requirements found.` |
| Classifier checkpoint integrity & forward checks | `python scripts/verify_models.py` | All 4 models `VERIFIED`, SHA-256 unchanged |
| Full pytest suite | `python -m pytest -v tests/` | **72 passed, 5 warnings** (`0` failed, `0` skipped) |
| Lifecycle & concurrency tests | `tests/test_backlog_1_1_a_lifecycle_and_cache.py` | **10 passed** (`INF-002`: 4 tests; `INF-003`: 6 tests) |

Key behaviors proven in `tests/test_backlog_1_1_a_lifecycle_and_cache.py`:

- **INF-002 `weakref` Release**: Prior uncached `LoadedModelEntry` and `nn.Module` references are `None` (collected) **before** the next classifier begins loading across successful classification + Grad-CAM + LIME, simulated classification exceptions, simulated XAI exceptions, 3 repeated comparative cycles, and real checkpoint integration (`resnet18`, `densenet121`, `vgg16`, `davit_tiny`).
- **INF-003 Concurrency & Bounds**: 6-thread barrier miss triggers `1` load across `acquire_model()` and `1` load across `get_model()`; load failure propagates identically across 4 threads, leaves `inflight_load_keys() == []`, and succeeds on retry; CPU-fallback deduplication avoids duplicate entries; tight `max_cached_models=1` bounded waits succeed on timely lease exit, join in-flight peers cleanly, and raise `CacheCapacityError` after timeout without evicting active leases; active leases defer `clear_cache()` until exit; `max_cached_models=0` behaves as uncached; 6-thread concurrent `acquire_model` + forward + Grad-CAM completes deadlock-free.

---

## 4. Benchmarks & Honest Memory Interpretation

Recorded via `python scripts/benchmark.py` (`outputs/benchmarks/backlog_1_1_a_benchmark.json` and `docs/BENCHMARKS.md`):

- **Comparative Cached (`cache_models=True, max_cached_models=4`, 4 models + `PSPNet`)**:
  - Cold run: `7,125.74 ms` (`status="partial_success"` due to `PSPNet` returning `degraded` on the synthetic test image)
  - Second run: `3,051.21 ms`
  - End RSS: `1,049.59 MB`, Peak `ru_maxrss`: `1,642.73 MB`
- **Comparative Uncached (`cache_models=False`, 4 models + `PSPNet`)**:
  - Cold run: `8,141.01 ms`, Second run: `6,988.27 ms`
  - End RSS: `1,070.88 MB`, Peak `ru_maxrss`: `1,884.16 MB`
- **Uncached Model Transitions Across 2 Repeated Runs (`GRADCAM`, `run_segmentation=False`)**:
  - `previous_models_alive == []` before every single transition (`8/8` transitions across Run 1 & Run 2) and `models_alive_at_end == []`.
  - Run 1 (`5,971.45 ms`): RSS before `resnet18` `565.97 MB` -> before `densenet121` `718.03 MB` -> before `vgg16` `878.19 MB` -> after `vgg16` load `2,163.42 MB` -> before `davit_tiny` `2,461.53 MB` -> Run 1 end `1,424.89 MB`.
  - Run 2 (`6,003.07 ms`): RSS stabilized lower across reuse (`1,425.27 MB` -> `1,338.17 MB` -> `1,353.95 MB` -> `1,838.16 MB` -> Run 2 end `1,223.61 MB`, subprocess peak `2,463.98 MB`).
  - **Python Reference Release vs. OS RSS**: Python reference release (`weakref() is None` == `0` retained models) guarantees prompt Python/PyTorch object destruction before the next checkpoint load, eliminating Python reference leaks. Native process RSS still reflects macOS `malloc` and PyTorch CPU allocator free-list retention rather than guaranteed immediate `munmap` back to the OS, and transient peaks remain governed by `vgg16` (`512.21 MB` checkpoint + Grad-CAM intermediates).
- **Concurrent Single-Flight Cold Miss (`resnet18`, 6 threads behind barrier)**:
  - `actual_checkpoint_loads = 1`, `distinct_model_instances = 1`, `max_observed_cache_size = 1`, `final_active_leases = 0`, `final_inflight_keys = []`, `elapsed_ms = 213.56 ms`, `end_rss_mb = 670.81 MB`.

---

## 5. Backlog Status Summary After Phase 1.1.A

- **Resolved (`2`)**: `INF-002`, `INF-003`
- **Still Open (`11`)**: `INF-001`, `INF-004`, `INF-005`, `SCI-001`, `SCI-002`, `SCI-003`, `SCI-004`, `SCI-005`, `SCI-006`, `SCI-007`, `SCI-008`
