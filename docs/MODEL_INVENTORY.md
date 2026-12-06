# RadiLens V2 — Model Inventory

All four classifiers are stored under `models/` (gitignored) and loaded strictly via `torch.load(..., map_location="cpu", weights_only=True)` in `eval()` mode.

## 1. Classifier Checkpoints

| Model ID | File | Size (Bytes) | SHA-256 | Architecture | Parameters | Format |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| `resnet18` | `resnet18_pneumonia_full_dataset.pth` | `44,792,843` | `1b219c5edff84478f63c49563b8bd83b181d510c770aa5c1ba005c6f3bd2b94a` | `torchvision.models.resnet18` (`fc: Linear(512, 2)`) | `11,187,158` | `model_state_dict` |
| `densenet121` | `densenet121_pneumonia_full_dataset.pth` | `28,448,800` | `a878b90ea93b6d413655798bd94b6b43e5bbee3cc99eef6fe04602560239d3c9` | `torchvision.models.densenet121` (`classifier: Linear(1024, 2)`) | `7,039,675` | `model_state_dict` |
| `vgg16` | `vgg16_pneumonia_full_dataset.pth` | `537,087,969` | `7872ed4b35adf718ce7d6c8e8322af9a3cc4594103762823f37532944e90bf57` | `torchvision.models.vgg16` (`classifier[6]: Linear(4096, 2)`) | `134,268,738` | `model_state_dict` |
| `davit_tiny` | `davit_tiny_pneumonia_full_dataset.pth` | `110,460,603` | `2b5dd547e7987d3f3377f4414858ce80fe062c6a5c468b551310d2661d31851c` | `timm` `davit_tiny.msft_in1k` (`head.fc: Linear(768, 2)`) | `27,592,706` | `model_state_dict` |

## 2. Extracted Training & Decision Metadata

| Model ID | Epoch | Val Loss | Val Accuracy (%) | Class Names (`0 -> 1`) | Input Size | Threshold | Threshold Provenance |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| `resnet18` | 4 | 0.316584 | 85.74 | `['NORMAL', 'PNEUMONIA']` | `224` | `0.50` | `provisional_default` (absent in checkpoint) |
| `densenet121` | 5 | 0.312208 | 85.04 | `['NORMAL', 'PNEUMONIA']` | `224` | `0.40` | `checkpoint_metadata` |
| `vgg16` | 4 | 0.310043 | 86.39 | `['NORMAL', 'PNEUMONIA']` | `None` (224×224 inferred from `25088 = 512×7×7`) | `0.50` | `provisional_default` (absent in checkpoint) |
| `davit_tiny` | 4 | 0.300832 | 86.35 | `['NORMAL', 'PNEUMONIA']` | `224` | `0.50` | `checkpoint_metadata` |

## 3. XAI Target Layers

- **`resnet18`**: `model.layer4[-1]` (`BasicBlock`, output shape `(B, 512, 7, 7)`)
- **`densenet121`**: `model.features.norm5` (`BatchNorm2d`, output shape `(B, 1024, 7, 7)`)
- **`vgg16`**: `model.features[29]` (`ReLU` after last `Conv2d`, output shape `(B, 512, 14, 14)`)
- **`davit_tiny`**: `model.stages[-1]` (`DaVitStage`, verified NCHW output shape `(B, 768, 7, 7)`)

## 4. Lung Segmentation Model

- **Model**: `torchxrayvision.baseline_models.chestx_det.PSPNet`
- **Cached weights**: `~/.torchxrayvision/models_data/pspnet_chestxray_best_model_4.pth`
- **Targets extracted**: `'Left Lung'` (channel `4`) and `'Right Lung'` (channel `5`) out of 14 ChestX-Det anatomical channels.
