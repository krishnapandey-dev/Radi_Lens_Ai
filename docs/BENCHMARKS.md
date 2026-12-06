# RadiLens V2 — Phase 1 CPU & Memory Benchmarks

Measured via `python scripts/benchmark.py` on a synthetic `512×512` chest radiograph.

## 1. Benchmark Environment

- **Host OS**: `macOS-26.7.1-arm64-arm-64bit`
- **CPU**: Apple M1 (8 logical cores)
- **System RAM**: `8.0 GiB`
- **Python / PyTorch**: Python `3.11.15`, PyTorch `2.15.0`
- **Execution Device**: `cpu`
- **Baseline Process RSS**: `563.39 MB`
- **Peak Process RSS (across full benchmark)**: `2,335.75 MB`

## 2. Classifier Benchmarks (Isolated Load + CPU Inference)

| Model | Checkpoint (MB) | Parameters | Load Time (ms) | Cold Inf (ms) | Warm Mean Inf (ms) | Warm Min Inf (ms) | RSS After Load (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | 42.72 | 11,187,158 | 218.18 | 14.74 | 16.93 | 14.70 | 673.80 |
| `densenet121` | 27.13 | 7,039,675 | 223.31 | 41.14 | 28.48 | 27.56 | 1283.72 |
| `vgg16` | 512.21 | 134,268,738 | 2926.27 | 97.85 | 91.63 | 71.53 | 2002.52 |
| `davit_tiny` | 105.34 | 27,592,706 | 614.47 | 213.88 | 222.92 | 196.04 | 939.84 |

## 3. Lung Segmentation (`PSPNet`)

- **Cold-start (weights load + 512×512 inference)**: `1,975.63 ms`
- **Warm mean latency**: `1,245.89 ms`
- **Process RSS after segmentation**: `1,805.19 MB`

## 4. XAI Execution Latency (ms) & Process RSS (MB)

> Budget settings for benchmark: LIME `num_samples=60` (`batch_size=16`); SHAP `PartitionExplainer` `max_evals=32` (`batch_size=8`).

| Model | Grad-CAM (ms) | Grad-CAM++ (ms) | LIME (ms) | SHAP (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `resnet18` | 114.86 | 46.73 | 1,870.98 | 4,214.61 |
| `densenet121` | 99.71 | 111.39 | 5,260.79 | 1,544.45 |
| `vgg16` | 345.13 | 274.73 | 8,050.92 | 5,111.36 |
| `davit_tiny` | 553.38 | 495.02 | 3,413.82 | 4,912.11 |

## 5. End-to-End Pipeline Latency

- **Quick Mode** (`resnet18` + `PSPNet` segmentation + `Grad-CAM`): `1,477.82 ms`
- **Comparative Mode** (all 4 classifiers + `PSPNet` segmentation, no XAI): `5,476.14 ms`

## 6. Deployment Memory Considerations

- **VGG16 footprint**: With 134.3M parameters (`512.21 MB` on disk), VGG16 pushes process RSS past `2.0 GB` (peaking at `2.34 GB` during perturbation XAI). On low-RAM cloud VMs (e.g., 1–2 GB instances), disable `cache_models` or unload `vgg16` between comparative requests (`registry.unload_model("vgg16")`).
- **Perturbation XAI cost**: LIME and SHAP run dozens of batched forward passes per explanation (`1.5–8.1 s` on M1 CPU). Keep them strictly on-demand via bounded budgets (`RADILENS_LIME_NUM_SAMPLES`, `RADILENS_SHAP_MAX_EVALS`).
- **Oracle Cloud ARM64**: Not yet tested on Linux ARM64; compatibility must be verified directly in the target Linux ARM64 environment before deployment.
