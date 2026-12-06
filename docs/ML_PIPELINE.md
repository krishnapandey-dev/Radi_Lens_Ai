# RadiLens V2 — ML Pipeline Architecture

## 1. Stage Breakdown

1. **Image Validation (`backend/ml/validation.py`)**
   - Decodes actual image bytes via Pillow (`Image.verify()` + full pixel load) rather than trusting file extensions.
   - Accepts `JPEG` and `PNG`, rejects empty, corrupt, oversized, or unsupported formats.
   - Normalizes EXIF orientation via `ImageOps.exif_transpose` and converts to `RGB`.

2. **Lung Segmentation (`backend/ml/segmentation.py`)**
   - Uses pretrained `torchxrayvision.baseline_models.chestx_det.PSPNet` (`512×512` input scaled to `[-1024, 1024]`).
   - Non-square inputs are zero-padded to square before `512×512` resizing and un-padded back to exact original `(H, W)` dimensions to preserve aspect ratio and coordinate alignment without cropping lung edges.
   - Produces left lung mask, right lung mask, combined mask, lung-focused image, RGBA-blended overlay, and `MaskQualityIndicators` (dimension check, finiteness, coverage warnings if `<5%` or `>85%`).

3. **Preprocessing (`backend/ml/preprocessing.py`)**
   - Configurable `PreprocessingSpec` per model (`direct_bilinear` default or `resize_256_center_crop_224`).
   - Explicitly labeled `provenance="provisional"` because original training notebooks/scripts are absent from the repository, though `image_size=224` is confirmed in checkpoint metadata for ResNet18, DenseNet121, and DaViT-Tiny (and `ai-service/model.py` in `v1-backup` used `224×224` ImageNet normalization).
   - Shared `preprocess_rgb_batch()` ensures LIME and SHAP perturbation evaluators use the exact same normalization as standard inference.

4. **Classification (`backend/ml/classification.py`)**
   - Executes in `torch.inference_mode()` on CPU (or optional verified accelerator with CPU fallback).
   - Decision rule: `PNEUMONIA` when `P(PNEUMONIA) >= applied_threshold`, else `NORMAL`.
   - `compare_predictions()` reports votes, consensus/tie, min/max `P(PNEUMONIA)`, and explicit model disagreements without inventing an ensemble accuracy.

5. **Explainable AI (`backend/ml/explainability/`)**
   - **Grad-CAM** (`gradcam.py`): `pytorch_grad_cam.GradCAM` with verified NCHW spatial target layers.
   - **Grad-CAM++** (`gradcam_plus.py`): `pytorch_grad_cam.GradCAMPlusPlus` with verified target layers.
   - **LIME** (`lime_explainer.py`): `LimeImageExplainer` + deterministic `SLIC` superpixels (`n_segments=50`, configurable `num_samples` & `seed`).
   - **SHAP** (`shap_explainer.py`): `shap.Explainer` (`PartitionExplainer` + `shap.maskers.Image("inpaint_telea", (224, 224, 3))`) with bounded `max_evals` and `batch_size`, compatible with CNNs and DaViT-Tiny.
   - All overlays are resized back to original image dimensions `(W, H)` and saved under `outputs/xai/` when `save_artifacts=True`.

6. **Experimental Severity (`backend/ml/severity.py`)**
   - Pluggable `SeverityMethodology` interface (`ExperimentalAffectedAreaAssessor`).
   - Computes `affected_lung_percentage` only when both a valid lung mask and a caller-supplied candidate lesion mask are provided.
   - Never computes severity from classification confidence or unverified XAI heatmap thresholds; `rale_inspired_score_out_of_16` remains `None` and `severity_category` remains `"UNAVAILABLE_EXPERIMENTAL"` until a validated clinical methodology is supplied.

7. **Unified Pipeline (`backend/ml/pipeline.py`)**
   - Supports `quick`, `detailed`, and `comparative` execution modes returning Pydantic `AnalysisResponse`.
   - Each stage isolates failures independently (`status="partial_success"` if a subset fails; `status="failed"` if validation fails or all models fail).
