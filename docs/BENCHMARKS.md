# RadiLens V2 — Phase 1.1 CPU & Memory Benchmarks

Measured via `python scripts/benchmark.py` on a synthetic `512×512` chest radiograph with equivalent Phase 1 XAI budgets (`LIME num_samples=60`, `SHAP max_evals=32, batch_size=8`).

## 1. Benchmark Environment

- **Host OS**: `macOS-26.7.1-arm64-arm-64bit`
- **CPU**: Apple M1 (8 logical cores)
- **System RAM**: `8.0 GiB`
- **Python / PyTorch**: Python `3.11.15`, PyTorch `2.15.0`
- **Execution Device**: `cpu`
- **Baseline Process RSS**: `566.03 MB`
- **Peak Process RSS (full single-process benchmark)**: `2,533.91 MB`

## 2. Stage & Classifier Benchmarks

- **Image validation (`validate_and_load_image`, mean of 10 runs)**: `2.29 ms`
- **Image suitability (`ChestXRaySuitabilityAssessor.assess`, mean of 10 runs)**: `9.53 ms`

| Model | Checkpoint (MB) | Parameters | Load Time (ms) | Cold Inf (ms) | Warm Mean Inf (ms) | Warm Min Inf (ms) | RSS After Load (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | 42.72 | 11,187,158 | 206.04 | 12.09 | 11.67 | 11.54 | 675.80 |
| `densenet121` | 27.13 | 7,039,675 | 201.50 | 28.46 | 28.02 | 27.51 | 1260.47 |
| `vgg16` | 512.21 | 134,268,738 | 2835.04 | 161.62 | 93.20 | 82.55 | 2098.98 |
| `davit_tiny` | 105.34 | 27,592,706 | 540.27 | 178.73 | 173.37 | 166.62 | 1627.45 |

## 3. Lung Segmentation (`PSPNet`)

- **Cold-start (weights load + 512×512 inference)**: `1,908.15 ms` (status=`degraded` on synthetic ellipse image due to `<5%` lung coverage gate)
- **Warm mean latency**: `1,205.03 ms`

## 4. XAI Execution Latency (ms) & Process RSS (MB)

| Model | Grad-CAM (ms) | Grad-CAM++ (ms) | LIME (ms) | SHAP (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `resnet18` | 81.22 | 35.24 | 1,453.09 | 4,096.46 |
| `densenet121` | 98.65 | 91.13 | 5,241.06 | 1,540.29 |
| `vgg16` | 379.58 | 315.07 | 8,338.80 | 4,429.59 |
| `davit_tiny` | 470.62 | 452.65 | 3,892.16 | 4,690.84 |

## 5. End-to-End & Cached vs Uncached Comparative Subprocess Benchmarks

Each comparative mode was benchmarked in a freshly spawned OS subprocess:

| Configuration | Cold Run (ms) | Second Run (ms) | End Process RSS (MB) | Peak Process RSS (`ru_maxrss`, MB) |
| :--- | ---: | ---: | ---: | ---: |
| **Quick Mode** (`resnet18` + `PSPNet` + `Grad-CAM`) | `1,467.55` | — | — | — |
| **Comparative Cached** (`cache_models=True, max=4`) | `6,580.84` | `2,007.52` | `1,937.84` | `1,937.98` |
| **Comparative Uncached** (`cache_models=False`) | `6,078.47` | `5,948.75` | `1,154.34` | `1,999.97` |

### Trade-off Analysis vs Phase 1
- **Quick mode** (`1,467.55 ms` vs Phase 1 `1,477.82 ms`) shows negligible validation/suitability overhead (`~11.8 ms` combined).
- **Uncached comparative mode** reduces steady-state resident memory at end of run by **`783.50 MB`** (`1,154.34 MB` vs `1,937.84 MB` cached) at the cost of `~3.94 s` reload overhead on repeated runs (`5,948.75 ms` vs `2,007.52 ms` warm cached).
- Transient `ru_maxrss` peak remains `~2.00 GB` even uncached because loading VGG16's `512.21 MB` checkpoint temporarily holds state-dict + module weights in process memory, and OS memory reclamation after `del`/`gc.collect()` is not instantaneous.
