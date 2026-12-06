# RadiLens V2 — Phase 1.2 CPU & Memory Benchmarks

Measured via `python scripts/benchmark.py` on a synthetic `512×512` chest radiograph (`LIME num_samples=60`, `SHAP max_evals=32, batch_size=8`, `save_artifacts=True` including signed positive/negative overlays and `.npz` raw artifacts).

## 1. Benchmark Environment

- **Host OS**: `macOS-26.7.1-arm64-arm-64bit`
- **CPU**: Apple M1 (8 logical cores)
- **System RAM**: `8.0 GiB`
- **Python / PyTorch**: Python `3.11.15`, PyTorch `2.15.0`
- **Execution Device**: `cpu`
- **Baseline Process RSS**: `566.03 MB` *(single-process benchmark peak RSS with artifact saving: `2,694.44 MB`)*

## 2. Stage & Geometric Overhead (Mean of 10 Runs)

- **Image validation (`validate_and_load_image`)**: `2.30 ms`
- **Image suitability (`ChestXRaySuitabilityAssessor.assess`)**: `9.53 ms`
- **Geometric inverse mapping (`compute_spatial_transform` + `inverse_map_to_original`)**: `0.69 ms`
- **Signed diverging visualization rendering (4 overlays)**: `49.05 ms`

## 3. Classifier Benchmarks

| Model | Checkpoint (MB) | Instantiated Params | Load Time (ms) | Cold Inf (ms) | Warm Mean Inf (ms) | Warm Min Inf (ms) | RSS After Load (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | 42.72 | 11,177,538 | 207.25 | 12.46 | 11.77 | 11.55 | 686.44 |
| `densenet121` | 27.13 | 6,955,906 | 203.91 | 30.20 | 28.10 | 27.82 | 1261.92 |
| `vgg16` | 512.21 | 134,268,738 | 2861.27 | 87.05 | 70.43 | 69.41 | 2325.92 |
| `davit_tiny` | 105.34 | 27,592,706 | 527.47 | 202.72 | 209.89 | 205.25 | 1811.69 |

## 4. Lung Segmentation (`PSPNet`)

- **Cold-start (weights load + 512×512 inference)**: `1,887.88 ms` (`degraded` on synthetic geometric ellipse)
- **Warm mean latency**: `1,229.91 ms`

## 5. XAI Execution Latency (ms) & Process RSS (MB) — Including Artifact Saving

| Model | Grad-CAM (ms) | Grad-CAM++ (ms) | LIME (ms) | SHAP (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `resnet18` | 106.97 | 35.53 | 1,481.77 | 4,194.67 |
| `densenet121` | 101.07 | 93.80 | 5,020.92 | 1,539.20 |
| `vgg16` | 279.04 | 240.39 | 7,587.65 | 4,261.32 |
| `davit_tiny` | 509.27 | 492.82 | 3,338.37 | 5,023.19 |

## 6. End-to-End & Cached vs Uncached Comparative Subprocess Benchmarks

| Configuration | Cold Run (ms) | Second Run (ms) | End Process RSS (MB) | Peak Process RSS (`ru_maxrss`, MB) |
| :--- | ---: | ---: | ---: | ---: |
| **Quick Mode** (`resnet18` + `PSPNet` + `Grad-CAM`) | `1,463.48` | — | — | — |
| **Comparative Cached** (`cache_models=True, max=4`) | `5,832.64` | `2,221.83` | `2,004.38` | `2,004.50` |
| **Comparative Uncached** (`cache_models=False`) | `6,177.75` | `6,355.66` | `981.81` | `2,232.86` |

> Uncached steady-state RSS (`981.81 MB`) is `1,022.57 MB` lower than cached (`2,004.38 MB`), while transient peak `ru_maxrss` (`2,232.86 MB`) remains dominated by loading VGG16's `512.21 MB` checkpoint.
