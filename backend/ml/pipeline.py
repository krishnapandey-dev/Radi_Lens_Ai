"""Unified multi-stage inference orchestration pipeline for RadiLens V2."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from backend.config import EngineConfig, get_default_config
from backend.ml.architectures import resolve_device
from backend.ml.classification import compare_predictions, predict_single
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.explainability.gradcam_plus import explain_gradcam_plus
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.explainability.shap_explainer import explain_shap
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import LoadedModelEntry, ModelRegistry
from backend.ml.segmentation import LungSegmenter, SegmentationBundle
from backend.ml.severity import ExperimentalAffectedAreaAssessor, SeverityMethodology
from backend.ml.validation import validate_and_load_image
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResponse,
    ExplanationResult,
    ModelPrediction,
    SegmentationResult,
    SeverityResult,
    XAITechnique,
)


class RadiLensPipeline:
    """Orchestrates validation, segmentation, classification, XAI, and experimental severity."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        registry: ModelRegistry | None = None,
        segmenter: LungSegmenter | None = None,
        severity_assessor: SeverityMethodology | None = None,
    ) -> None:
        self.config = config or get_default_config()
        self.registry = registry or ModelRegistry(config=self.config)
        self.segmenter = segmenter or LungSegmenter(config=self.config)
        self.severity_assessor = severity_assessor or ExperimentalAffectedAreaAssessor()

    def _resolve_requested_models(self, request: AnalysisRequest) -> list[str]:
        if request.mode == AnalysisMode.COMPARATIVE:
            return list(request.model_ids or self.registry.supported_models)
        if request.model_ids:
            return list(request.model_ids)
        return [request.primary_model_id]

    def _resolve_explanations(self, request: AnalysisRequest) -> list[XAITechnique]:
        if request.mode == AnalysisMode.QUICK:
            # Quick mode permits optional Grad-CAM only; never runs all 16 combinations automatically.
            return [t for t in request.explanations if t == XAITechnique.GRADCAM]
        return list(request.explanations)

    def _run_explanation(
        self,
        technique: XAITechnique,
        entry: LoadedModelEntry,
        input_tensor,
        rgb_224: np.ndarray,
        original_image,
        target_class_index: int,
        request: AnalysisRequest,
        request_id: str,
    ) -> ExplanationResult:
        if technique == XAITechnique.GRADCAM:
            return explain_gradcam(
                entry=entry,
                input_tensor=input_tensor,
                original_image=original_image,
                target_class_index=target_class_index,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
            )
        if technique == XAITechnique.GRADCAM_PLUS:
            return explain_gradcam_plus(
                entry=entry,
                input_tensor=input_tensor,
                original_image=original_image,
                target_class_index=target_class_index,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
            )
        if technique == XAITechnique.LIME:
            return explain_lime(
                entry=entry,
                rgb_224=rgb_224,
                original_image=original_image,
                target_class_index=target_class_index,
                num_samples=request.lime_num_samples,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
            )
        if technique == XAITechnique.SHAP:
            return explain_shap(
                entry=entry,
                rgb_224=rgb_224,
                original_image=original_image,
                target_class_index=target_class_index,
                max_evals=request.shap_max_evals,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
            )
        raise ValueError(f"Unsupported XAI technique: {technique}")

    def analyze(
        self,
        image_source: Path | str | bytes,
        request: AnalysisRequest | None = None,
        candidate_region_mask: np.ndarray | None = None,
        candidate_mask_source: str | None = None,
    ) -> AnalysisResponse:
        """Execute the configured inference pipeline end-to-end with isolated stage errors."""
        t0 = time.perf_counter()
        req = request or AnalysisRequest()
        req_id = uuid.uuid4().hex[:12]
        device = resolve_device(self.config.device_preference)
        errors: list[str] = []

        # 1. Validate and decode image content
        validation, original_img = validate_and_load_image(image_source, config=self.config)
        if not validation.valid or original_img is None:
            return AnalysisResponse(
                request_id=req_id,
                mode=req.mode,
                status="failed",
                device_used=device.type,
                is_synthetic_test_input=req.is_synthetic_test_input,
                validation=validation,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                errors=[validation.error or "Image validation failed."],
            )

        # 2. Lung segmentation (optional, isolated from classifier failure)
        seg_bundle: SegmentationBundle | None = None
        if req.run_segmentation:
            seg_bundle = self.segmenter.segment(
                original_img,
                save_artifacts=req.save_artifacts,
                artifact_prefix=req_id,
            )
            seg_result = seg_bundle.result
            if seg_result.status == "failed" and seg_result.error:
                errors.append(f"segmentation: {seg_result.error}")
        else:
            seg_result = SegmentationResult(
                status="skipped",
                original_size=original_img.size,
            )

        # Choose input image for classification (configurable; default is original image)
        classifier_pil = original_img
        used_lung_focused = False
        if (
            req.use_lung_focused_input
            and seg_bundle is not None
            and seg_bundle.result.status == "success"
            and seg_bundle.lung_focused_image is not None
        ):
            classifier_pil = seg_bundle.lung_focused_image
            used_lung_focused = True

        # 3. Classification across requested models
        requested_models = self._resolve_requested_models(req)
        predictions: dict[str, ModelPrediction] = {}
        loaded_entries: dict[str, LoadedModelEntry] = {}
        prepared_inputs: dict[str, tuple] = {}

        for model_id in requested_models:
            try:
                entry = self.registry.get_model(model_id)
                loaded_entries[model_id] = entry
                tensor, rgb_224 = prepare_classifier_inputs(
                    classifier_pil,
                    entry.registration.preprocessing,
                )
                prepared_inputs[model_id] = (tensor, rgb_224)
                pred = predict_single(
                    entry,
                    tensor,
                    used_lung_focused_input=used_lung_focused,
                )
                predictions[model_id] = pred
                if pred.status == "failed" and pred.error:
                    errors.append(f"classification[{model_id}]: {pred.error}")
            except Exception as exc:
                err_msg = str(exc)
                errors.append(f"classification[{model_id}]: {err_msg}")
                predictions[model_id] = ModelPrediction(
                    model_id=model_id,
                    architecture=model_id,
                    status="failed",
                    error=err_msg,
                )

        # 4. Cross-model comparison
        comparison = None
        if req.mode == AnalysisMode.COMPARATIVE or len(requested_models) > 1:
            comparison = compare_predictions(requested_models, predictions)

        # 5. On-demand Explainable AI
        explanations: list[ExplanationResult] = []
        techniques = self._resolve_explanations(req)
        for model_id in requested_models:
            entry = loaded_entries.get(model_id)
            pred = predictions.get(model_id)
            if entry is None or pred is None or pred.status != "success":
                continue

            if req.target_class_index is not None:
                target_idx = req.target_class_index
            else:
                target_idx = entry.metadata.class_to_index.get(
                    pred.predicted_class or "PNEUMONIA",
                    1,
                )

            tensor, rgb_224 = prepared_inputs[model_id]
            for tech in techniques:
                exp = self._run_explanation(
                    technique=tech,
                    entry=entry,
                    input_tensor=tensor,
                    rgb_224=rgb_224,
                    original_image=original_img,
                    target_class_index=target_idx,
                    request=req,
                    request_id=req_id,
                )
                explanations.append(exp)
                if exp.status == "failed" and exp.error:
                    errors.append(f"xai[{model_id}:{tech.value}]: {exp.error}")

        # 6. Experimental severity assessment (detailed & comparative modes)
        severity: SeverityResult | None = None
        if req.mode in (AnalysisMode.DETAILED, AnalysisMode.COMPARATIVE):
            combined_mask = seg_bundle.combined_mask if seg_bundle is not None else None
            severity = self.severity_assessor.evaluate(
                combined_lung_mask=combined_mask,
                candidate_region_mask=candidate_region_mask,
                candidate_mask_source=candidate_mask_source,
            )

        success_count = sum(1 for p in predictions.values() if p.status == "success")
        if success_count == 0:
            overall_status = "failed"
        elif errors:
            overall_status = "partial_success"
        else:
            overall_status = "success"

        return AnalysisResponse(
            request_id=req_id,
            mode=req.mode,
            status=overall_status,
            device_used=device.type,
            is_synthetic_test_input=req.is_synthetic_test_input,
            validation=validation,
            segmentation=seg_result,
            predictions=predictions,
            comparison=comparison,
            explanations=explanations,
            severity=severity,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            errors=errors,
        )
