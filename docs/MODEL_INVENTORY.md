# RadiLens V2 — Model Inventory (Phase 1.2 Audited)

All four classifiers are stored under `models/` (gitignored) and loaded strictly via `torch.load(..., map_location="cpu", weights_only=True)` in `eval()` mode.

## 1. Classifier Checkpoints & Instantiated Parameter Breakdown

Parameter counts below are computed from the instantiated `nn.Module` (`model.parameters()` and `model.buffers()`), distinguishing trainable parameters from BatchNorm registered buffers (`running_mean`, `running_var`, `num_batches_tracked`).

| Model ID | File | Size (Bytes) | SHA-256 | Trainable / Total Params | Registered Buffers | State-Dict Elements |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `resnet18` | `resnet18_pneumonia_full_dataset.pth` | `44,792,843` | `1b219c5edff84478f63c49563b8bd83b181d510c770aa5c1ba005c6f3bd2b94a` | `11,177,538` | `9,620` | `11,187,158` |
| `densenet121` | `densenet121_pneumonia_full_dataset.pth` | `28,448,800` | `a878b90ea93b6d413655798bd94b6b43e5bbee3cc99eef6fe04602560239d3c9` | `6,955,906` | `83,769` | `7,039,675` |
| `vgg16` | `vgg16_pneumonia_full_dataset.pth` | `537,087,969` | `7872ed4b35adf718ce7d6c8e8322af9a3cc4594103762823f37532944e90bf57` | `134,268,738` | `0` | `134,268,738` |
| `davit_tiny` | `davit_tiny_pneumonia_full_dataset.pth` | `110,460,603` | `2b5dd547e7987d3f3377f4414858ce80fe062c6a5c468b551310d2661d31851c` | `27,592,706` | `0` | `27,592,706` |

## 2. Training Metadata, Threshold Provenance & Accuracy Context

| Model ID | Epoch | Checkpoint Val Loss | Checkpoint Val Acc (%) | V1 Report Test Acc *(earlier weights)* | Independent Held-Out Acc | Class Mapping (`0 -> 1`) | Threshold & Provenance |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `resnet18` | 4 | 0.316584 | 85.74 | `0.88` (4,882 samples) | Not evaluated | `NORMAL: 0, PNEUMONIA: 1` | `0.50` (`provisional_default`) |
| `densenet121` | 5 | 0.312208 | 85.04 | `0.76` (4,882 samples) | Not evaluated | `NORMAL: 0, PNEUMONIA: 1` | `0.40` (`checkpoint_metadata`) |
| `vgg16` | 4 | 0.310043 | 86.39 | `0.82` (4,882 samples) | Not evaluated | `NORMAL: 0, PNEUMONIA: 1` | `0.50` (`provisional_default`) |
| `davit_tiny` | 4 | 0.300832 | 86.35 | Not in V1 report | Not evaluated | `NORMAL: 0, PNEUMONIA: 1` | `0.50` (`checkpoint_metadata`) |

> Note: Checkpoint `val_accuracy` comes from training metadata embedded in `models/*.pth` (`float32` weights). V1 project-report accuracies were measured on an earlier V1 checkpoint set and are not directly verified against the updated `*_pneumonia_full_dataset.pth` checkpoints.

## 3. XAI Target Layers

- **`resnet18`**: `model.layer4[-1]` (`BasicBlock`, `(B, 512, 7, 7)`)
- **`densenet121`**: `model.features.norm5` (`BatchNorm2d`, `(B, 1024, 7, 7)`)
- **`vgg16`**: `model.features[29]` (`ReLU` after final `Conv2d`, `(B, 512, 14, 14)`)
- **`davit_tiny`**: `model.stages[-1]` (`DaVitStage`, verified `NCHW` `(B, 768, 7, 7)`)

## 4. Lung Segmentation Model

- **Model**: `torchxrayvision.baseline_models.chestx_det.PSPNet` (`torchxrayvision==1.5.7`)
- **Weight Source**: `https://github.com/mlmed/torchxrayvision/releases/download/v1/pspnet_chestxray_best_model_4.pth` (cached in `~/.torchxrayvision/models_data/`)
- **Dataset Origin**: ChestX-Det (Lian et al., *IEEE TMI* 2021)
- **Targets Used**: `'Left Lung'` (index `4`) and `'Right Lung'` (index `5`) out of 14 anatomical targets.
