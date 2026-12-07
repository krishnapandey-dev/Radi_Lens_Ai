"""Unified multi-stage inference orchestration pipeline with exact spatial alignment and gating."""

from __future__ import annotations

import gc
import logging
import time
import uuid
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

import numpy as np
from pydantic import ValidationError

from backend.config import EngineConfig, get_default_config
from backend.ml.architectures import resolve_device
from backend.ml.classification import compare_predictions, predict_single
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.explainability.gradcam_plus import explain_gradcam_plus
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.explainability.shap_explainer import explain_shap
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.regional_attribution import compute_regional_lung_attribution
from backend.ml.registry import LoadedModelEntry, ModelRegistry
from backend.ml.security import (
    ResourceBudgetError,
    resolve_requested_models,
    sanitize_error_message,
    validate_request_budget,
)
from backend.ml.segmentation import LungSegmenter, SegmentationBundle
from backend.ml.severity import (
    ExperimentalAffectedAreaAssessor,
    SeverityMethodology,
    compute_attribution_coverage_proxy,
    compute_rale_inspired_attribution_extent,
)
from backend.ml.suitability import ChestXRaySuitabilityAssessor
from backend.ml.validation import validate_and_load_image
from backend.schemas import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResponse,
    ExplanationResult,
    ModelId,
    ModelPrediction,
    PreprocessingSpec,
    SegmentationResult,
    SeverityResult,
    SpatialTransform,
    SuitabilityOutcome,
    SuitabilityResult,
    UploadValidationDecision,
    ValidationResult,
    XAITechnique,
)


class RadiLensPipeline:
    """Orchestrates request validation, security, suitability, segmentation, classification, XAI, and severity."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        registry: ModelRegistry | None = None,
        segmenter: LungSegmenter | None = None,
        severity_assessor: SeverityMethodology | None = None,
        suitability_assessor: ChestXRaySuitabilityAssessor | None = None,
    ) -> None:
        self.config = config or get_default_config()
        self.registry = registry or ModelRegistry(config=self.config)
        self.segmenter = segmenter or LungSegmenter(config=self.config)
        self.severity_assessor = severity_assessor or ExperimentalAffectedAreaAssessor()
        self.suitability_assessor = suitability_assessor or ChestXRaySuitabilityAssessor(config=self.config)

    def _run_explanation(
        self,
        technique: XAITechnique,
        entry: LoadedModelEntry,
        input_tensor,
        rgb_224: np.ndarray,
        original_image,
        target_class_index: int,
        spatial_transform: SpatialTransform,
        preprocessing_spec: PreprocessingSpec,
        request: AnalysisRequest,
        budget: dict[str, int],
        request_id: str,
        raw_map_sink: list[np.ndarray] | None = None,
    ) -> ExplanationResult:
        if technique == XAITechnique.GRADCAM:
            return explain_gradcam(
                entry=entry,
                input_tensor=input_tensor,
                original_image=original_image,
                target_class_index=target_class_index,
                spatial_transform=spatial_transform,
                preprocessing_spec=preprocessing_spec,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
                raw_map_sink=raw_map_sink,
            )
        if technique == XAITechnique.GRADCAM_PLUS:
            return explain_gradcam_plus(
                entry=entry,
                input_tensor=input_tensor,
                original_image=original_image,
                target_class_index=target_class_index,
                spatial_transform=spatial_transform,
                preprocessing_spec=preprocessing_spec,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
                raw_map_sink=raw_map_sink,
            )
        if technique == XAITechnique.LIME:
            return explain_lime(
                entry=entry,
                rgb_224=rgb_224,
                original_image=original_image,
                target_class_index=target_class_index,
                num_samples=budget["lime_num_samples"],
                batch_size=budget["lime_batch_size"],
                spatial_transform=spatial_transform,
                preprocessing_spec=preprocessing_spec,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
                raw_map_sink=raw_map_sink,
            )
        if technique == XAITechnique.SHAP:
            return explain_shap(
                entry=entry,
                rgb_224=rgb_224,
                original_image=original_image,
                target_class_index=target_class_index,
                max_evals=budget["shap_max_evals"],
                batch_size=budget["shap_batch_size"],
                spatial_transform=spatial_transform,
                preprocessing_spec=preprocessing_spec,
                save_artifacts=request.save_artifacts,
                artifact_prefix=request_id,
                config=self.config,
                raw_map_sink=raw_map_sink,
            )
        raise ValueError(f"Unsupported XAI technique: {technique}")

    def _execute_single_model(
        self,
        model_id: str,
        classifier_pil,
        original_img,
        validation: ValidationResult,
        used_lung_focused: bool,
        actual_input_used: str,
        techniques: list[XAITechnique],
        req: AnalysisRequest,
        budget: dict[str, int],
        req_id: str,
        capture_proxy_candidate: bool,
        seg_bundle: SegmentationBundle | None = None,
        on_explanation_step: Callable[[bool], None] | None = None,
        pneumonia_gradcam_sink: list[tuple[np.ndarray, SpatialTransform, str]] | None = None,
    ) -> tuple[
        ModelPrediction,
        list[ExplanationResult],
        tuple[ExplanationResult, np.ndarray, SpatialTransform] | None,
        list[str],
        list[str],
        list[str],
        list[str],
        list[str],
    ]:
        """Execute one classifier and its explanations in an isolated stack frame.

        Ensures all strong references to `entry`, `entry.model`, intermediate tensors, and
        exception tracebacks are released upon return before the next checkpoint is loaded.
        """
        model_explanations: list[ExplanationResult] = []
        model_errors: list[str] = []
        model_warnings: list[str] = []
        executed_ops: list[str] = []
        failed_ops: list[str] = []
        skipped_ops: list[str] = []
        proxy_candidate: tuple[ExplanationResult, np.ndarray, SpatialTransform] | None = None

        entry: LoadedModelEntry | None = None
        tensor = None
        rgb_224 = None
        pred: ModelPrediction | None = None

        try:
            with self.registry.acquire_model(model_id) as acquired:
                entry = acquired
                spec = entry.registration.preprocessing
                if req.preprocessing_override:
                    override = req.preprocessing_override.get(ModelId(model_id))
                    if override is not None:
                        if not self.config.allow_preprocessing_override:
                            raise ResourceBudgetError(
                                "preprocessing_override is disabled by server configuration."
                            )
                        spec = override.model_copy(
                            update={
                                "provenance": "research_override",
                                "notes": f"Server-authorized research override applied. {override.notes}",
                            }
                        )

                tensor, rgb_224, spatial_transform = prepare_classifier_inputs(
                    classifier_pil,
                    spec,
                    encoded_width=validation.encoded_width,
                    encoded_height=validation.encoded_height,
                    exif_transposed=validation.exif_transposed,
                )
                pred = predict_single(
                    entry=entry,
                    input_tensor=tensor,
                    used_lung_focused_input=used_lung_focused,
                    actual_input_used=actual_input_used,
                    preprocessing_spec=spec,
                )

                if pred.status == "success":
                    executed_ops.append(f"classification:{model_id}")
                    if req.target_class_index is not None:
                        target_idx = req.target_class_index
                    else:
                        target_idx = entry.metadata.class_to_index.get(
                            pred.predicted_class or "PNEUMONIA",
                            1,
                        )

                    pneumonia_idx = entry.metadata.class_to_index.get("PNEUMONIA", 1)
                    pneumonia_gradcam_captured = False

                    for tech in techniques:
                        need_raw_proxy = capture_proxy_candidate and proxy_candidate is None
                        need_pneu_gradcam = (
                            pneumonia_gradcam_sink is not None
                            and not pneumonia_gradcam_captured
                            and tech == XAITechnique.GRADCAM
                            and target_idx == pneumonia_idx
                        )
                        has_seg_masks = (
                            seg_bundle is not None
                            and seg_bundle.result.status == "success"
                            and seg_bundle.left_mask is not None
                            and seg_bundle.right_mask is not None
                        )
                        raw_sink: list[np.ndarray] | None = (
                            [] if (need_raw_proxy or has_seg_masks or need_pneu_gradcam) else None
                        )
                        try:
                            exp = self._run_explanation(
                                technique=tech,
                                entry=entry,
                                input_tensor=tensor,
                                rgb_224=rgb_224,
                                original_image=original_img,
                                target_class_index=target_idx,
                                spatial_transform=spatial_transform,
                                preprocessing_spec=spec,
                                request=req,
                                budget=budget,
                                request_id=req_id,
                                raw_map_sink=raw_sink,
                            )
                        except Exception as xai_exc:
                            exp = ExplanationResult(
                                model_id=model_id,
                                technique=tech,
                                status="failed",
                                explained_target_class=entry.metadata.class_names[target_idx],
                                target_class_index=target_idx,
                                error=sanitize_error_message(xai_exc, f"xai_{model_id}_{tech.value}"),
                            )
                        if exp.status == "success" and has_seg_masks and raw_sink:
                            assert seg_bundle is not None
                            exp.regional_attribution = compute_regional_lung_attribution(
                                left_mask=seg_bundle.left_mask,
                                right_mask=seg_bundle.right_mask,
                                raw_attribution_map=raw_sink[0],
                                transform=spatial_transform,
                                model_id=model_id,
                                technique=tech,
                                explained_target_class=exp.explained_target_class,
                                attribution_type=exp.attribution_type,
                                attention_threshold=req.attribution_proxy_threshold,
                            )
                        model_explanations.append(exp)
                        if exp.status == "success":
                            executed_ops.append(f"xai:{model_id}:{tech.value}")
                            if "artifact_save_error" in exp.configuration:
                                model_warnings.append(
                                    f"xai[{model_id}:{tech.value}] artifact save skipped: "
                                    f"{exp.configuration['artifact_save_error']}"
                                )
                            if need_raw_proxy and raw_sink:
                                proxy_candidate = (
                                    exp,
                                    raw_sink[0],
                                    spatial_transform,
                                )
                            if need_pneu_gradcam and raw_sink and pneumonia_gradcam_sink is not None:
                                pneumonia_gradcam_sink.append(
                                    (raw_sink[0], spatial_transform, exp.explained_target_class)
                                )
                                pneumonia_gradcam_captured = True
                        else:
                            failed_ops.append(f"xai:{model_id}:{tech.value}")
                            model_errors.append(f"xai[{model_id}:{tech.value}]: {exp.error}")
                        if raw_sink is not None:
                            raw_sink.clear()
                            raw_sink = None
                        if on_explanation_step is not None:
                            try:
                                on_explanation_step(exp.status == "success")
                            except Exception:
                                pass

                    if (
                        pneumonia_gradcam_sink is not None
                        and not pneumonia_gradcam_captured
                        and seg_bundle is not None
                        and seg_bundle.result.status == "success"
                    ):
                        # Compute dedicated in-memory PNEUMONIA-target Grad-CAM without altering saved explanations.
                        p_sink: list[np.ndarray] = []
                        try:
                            no_save_req = req.model_copy(update={"save_artifacts": False})
                            p_exp = self._run_explanation(
                                technique=XAITechnique.GRADCAM,
                                entry=entry,
                                input_tensor=tensor,
                                rgb_224=rgb_224,
                                original_image=original_img,
                                target_class_index=pneumonia_idx,
                                spatial_transform=spatial_transform,
                                preprocessing_spec=spec,
                                request=no_save_req,
                                budget=budget,
                                request_id=req_id,
                                raw_map_sink=p_sink,
                            )
                            del no_save_req
                            if p_exp.status == "success" and p_sink:
                                pneumonia_gradcam_sink.append(
                                    (p_sink[0], spatial_transform, p_exp.explained_target_class)
                                )
                        except Exception as p_exc:
                            model_warnings.append(
                                f"Pneumonia-target Grad-CAM for RALE-inspired extent unavailable: {sanitize_error_message(p_exc, 'rale_gradcam')}"
                            )
                        finally:
                            p_sink.clear()
                else:
                    failed_ops.append(f"classification:{model_id}")
                    model_errors.append(f"classification[{model_id}]: {pred.error}")
                    for tech in techniques:
                        skipped_ops.append(f"xai:{model_id}:{tech.value}")
        except Exception as exc:
            err_msg = sanitize_error_message(exc, f"model_execution_{model_id}")
            model_errors.append(f"classification[{model_id}]: {err_msg}")
            failed_ops.append(f"classification:{model_id}")
            pred = ModelPrediction(
                model_id=model_id,
                architecture=model_id,
                status="failed",
                used_lung_focused_input=used_lung_focused,
                actual_input_used=actual_input_used,
                error=err_msg,
            )
            for tech in techniques:
                skipped_ops.append(f"xai:{model_id}:{tech.value}")
        finally:
            entry = None
            tensor = None
            rgb_224 = None

        assert pred is not None
        return (
            pred,
            model_explanations,
            proxy_candidate,
            model_errors,
            model_warnings,
            executed_ops,
            failed_ops,
            skipped_ops,
        )

    AUTO_VALIDATION_METHOD = "cxr_auto_validation_v1"
    AUTO_VALIDATION_POLICY_VERSION = "2026-12-08.v1"

    @staticmethod
    def _check_bilateral_lung_gate(
        seg_bundle: SegmentationBundle,
    ) -> tuple[bool, list[str], dict[str, object]]:
        """Shared bilateral anatomical lung gate used by both upload and inference validation."""
        q = seg_bundle.result.quality
        if (
            seg_bundle.result.status != "success"
            or q is None
            or not q.left_lung_present
            or not q.right_lung_present
            or not q.plausible_coverage
            or not q.plausible_geometry
            or seg_bundle.left_mask is None
            or seg_bundle.right_mask is None
        ):
            return (
                False,
                list(q.warnings if q else []) + [f"Segmentation status={seg_bundle.result.status}"],
                {"segmentation_status": seg_bundle.result.status},
            )

        left_xs = np.where(seg_bundle.left_mask > 0)[1]
        right_xs = np.where(seg_bundle.right_mask > 0)[1]
        if left_xs.size == 0 or right_xs.size == 0 or float(np.mean(left_xs)) <= float(np.mean(right_xs)):
            return (
                False,
                ["Anatomical left/right lung horizontal separation check failed."],
                {"segmentation_status": seg_bundle.result.status},
            )

        return (
            True,
            [],
            {
                "combined_lung_coverage": q.combined_lung_coverage,
                "left_lung_coverage": q.left_lung_coverage,
                "right_lung_coverage": q.right_lung_coverage,
            },
        )

    def validate_uploaded_image(
        self,
        image,
        *,
        sha256: str,
    ) -> UploadValidationDecision:
        """Run multi-gate server-side automatic upload validation bound to exact SHA-256 digest.

        Gates:
        1. Technical quality & chromatic check (rejects blank, over/underexposed, low-contrast, color images).
        2. Pretrained frontal/lateral view screening (rejects lateral views and low frontal scores < 0.85).
        3. Anatomical bilateral lung segmentation (PSPNet Left/Right lung presence, plausible coverage & geometry).
        """
        try:
            suitability = self.suitability_assessor.assess(image, config=self.config)
        except Exception as exc:
            return UploadValidationDecision(
                accepted=False,
                review_status="auto_rejected",
                method=self.AUTO_VALIDATION_METHOD,
                policy_version=self.AUTO_VALIDATION_POLICY_VERSION,
                validated_sha256=sha256,
                user_message="Unable to verify image quality automatically. Please try uploading a clear frontal chest X-ray.",
                reasons=[sanitize_error_message(exc, "auto_suitability")],
            )

        if (
            suitability.outcome == SuitabilityOutcome.REJECTED
            or suitability.radiographic_verification_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED"
        ):
            reasons = list(suitability.reasons)
            joined = " ".join(reasons).lower()
            if "color" in joined or "chromatic" in joined:
                msg = "Color photographs are not supported. Please upload a grayscale frontal chest X-ray (JPEG or PNG)."
            elif "lateral" in joined or "non-frontal" in joined:
                msg = "Lateral or non-frontal views are not supported. Please upload a frontal (PA/AP) chest X-ray."
            elif "blank" in joined or "underexposure" in joined or "overexposure" in joined or "contrast" in joined:
                msg = "Image contrast or exposure is too poor for analysis. Please upload a clearer frontal chest X-ray."
            elif "unavailable" in joined:
                msg = "Automatic X-ray verification is currently unavailable. Please try again shortly."
            else:
                msg = "This image could not be accepted as a valid frontal chest X-ray."
            return UploadValidationDecision(
                accepted=False,
                review_status="auto_rejected",
                method=self.AUTO_VALIDATION_METHOD,
                policy_version=self.AUTO_VALIDATION_POLICY_VERSION,
                validated_sha256=sha256,
                user_message=msg,
                reasons=reasons,
                checks={"suitability_status": suitability.radiographic_verification_status},
            )

        frontal_score = (
            suitability.verifier_scores.get("uncalibrated_frontal_score")
            if suitability.verifier_scores
            else None
        )
        if frontal_score is None or frontal_score < 0.85:
            return UploadValidationDecision(
                accepted=False,
                review_status="auto_rejected",
                method=self.AUTO_VALIDATION_METHOD,
                policy_version=self.AUTO_VALIDATION_POLICY_VERSION,
                validated_sha256=sha256,
                user_message="This image does not appear to be a standard frontal chest X-ray. Please upload a clear frontal (PA/AP) chest radiograph.",
                reasons=list(suitability.reasons) + [f"Frontal view score ({frontal_score}) below automatic acceptance threshold (0.85)."],
                checks={"frontal_score": frontal_score},
            )

        seg_bundle = self.segmenter.segment(image, save_artifacts=False)
        lung_ok, lung_reasons, lung_checks = self._check_bilateral_lung_gate(seg_bundle)
        if not lung_ok:
            msg = (
                "Lung field orientation could not be verified as a standard frontal chest X-ray."
                if "separation" in " ".join(lung_reasons).lower()
                else "Unable to detect clear bilateral lung fields in this image. Please upload a valid frontal chest X-ray."
            )
            return UploadValidationDecision(
                accepted=False,
                review_status="auto_rejected",
                method=self.AUTO_VALIDATION_METHOD,
                policy_version=self.AUTO_VALIDATION_POLICY_VERSION,
                validated_sha256=sha256,
                user_message=msg,
                reasons=lung_reasons,
                checks={"frontal_score": frontal_score, **lung_checks},
            )

        return UploadValidationDecision(
            accepted=True,
            review_status="auto_accepted",
            method=self.AUTO_VALIDATION_METHOD,
            policy_version=self.AUTO_VALIDATION_POLICY_VERSION,
            validated_sha256=sha256,
            user_message="Frontal chest X-ray validated automatically.",
            reasons=[
                "Passed technical quality, frontal view screening, and bilateral anatomical lung checks."
            ],
            checks={
                "frontal_score": frontal_score,
                **lung_checks,
            },
        )

    def analyze(
        self,
        image_source: Path | str | bytes,
        request: AnalysisRequest | dict | None = None,
        candidate_region_mask: np.ndarray | None = None,
        candidate_mask_source: str | None = None,
        candidate_coordinate_frame: str | None = None,
        *,
        trusted_reviewed_input: bool = False,
        auto_validated_input: bool = False,
        progress_callback: Callable[[str, int, int, int], None] | None = None,
    ) -> AnalysisResponse:
        """Run controlled research inference. trusted_reviewed_input is a trusted caller argument, never an upload/request field."""
        t0 = time.perf_counter()
        req_id = uuid.uuid4().hex[:12]
        device = resolve_device(self.config.device_preference)
        errors: list[str] = []
        warnings: list[str] = []

        def _emit(stage: str, pct: int, m_done: int, x_done: int) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage, pct, m_done, x_done)
                except Exception:
                    pass
        ops: dict[str, list[str]] = {
            "requested": [],
            "executed": [],
            "skipped": [],
            "failed": [],
        }

        # 0. Strict request & server resource-budget validation before loading models or images
        try:
            if request is None:
                req = AnalysisRequest()
            elif isinstance(request, dict):
                req = AnalysisRequest.model_validate(request)
            elif isinstance(request, AnalysisRequest):
                req = AnalysisRequest.model_validate(request.model_dump())
            else:
                raise TypeError(f"Invalid request type: {type(request).__name__}")

            requested_models = resolve_requested_models(req, self.registry.supported_models)
            expected_sizes = {
                mid: self.registry.get_registration(mid).preprocessing.input_size
                for mid in requested_models
            }
            budget = validate_request_budget(
                req,
                self.config,
                self.registry.supported_models,
                expected_input_sizes=expected_sizes,
            )
        except (ValidationError, ResourceBudgetError, TypeError, ValueError) as exc:
            err_msg = sanitize_error_message(exc, "request_validation")
            return AnalysisResponse(
                request_id=req_id,
                mode=request.mode if isinstance(request, AnalysisRequest) else AnalysisMode.QUICK,
                status="failed",
                device_used=device.type,
                validation=ValidationResult(valid=False, error="Skipped due to invalid request."),
                operations_summary={
                    "requested": ["request_validation"],
                    "executed": [],
                    "skipped": ["all"],
                    "failed": ["request_validation"],
                },
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                errors=[err_msg],
            )

        ops["requested"] = (
            ["validation", "suitability"]
            + (["segmentation"] if req.run_segmentation else [])
            + [f"classification:{m}" for m in requested_models]
            + [f"xai:{m}:{t.value}" for m in requested_models for t in req.explanations]
            + (["attribution_proxy"] if (req.mode in (AnalysisMode.DETAILED, AnalysisMode.COMPARATIVE, AnalysisMode.DEEP) and req.compute_attribution_proxy) else [])
            + (["severity"] if req.mode in (AnalysisMode.DETAILED, AnalysisMode.COMPARATIVE, AnalysisMode.DEEP) else [])
        )

        # 1. Secure pre-decode image validation
        validation, original_img = validate_and_load_image(image_source, config=self.config)
        if not validation.valid or original_img is None:
            ops["failed"].append("validation")
            ops["skipped"].extend(op for op in ops["requested"] if op != "validation")
            return AnalysisResponse(
                request_id=req_id,
                mode=req.mode,
                status="failed",
                device_used=device.type,
                is_synthetic_test_input=req.is_synthetic_test_input,
                validation=validation,
                operations_summary=ops,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                errors=[validation.error or "Image validation failed."],
            )
        ops["executed"].append("validation")

        # 2. Chest X-ray suitability and technical quality assessment
        try:
            suitability = self.suitability_assessor.assess(original_img, config=self.config)
        except Exception as exc:
            err_msg = sanitize_error_message(exc, "suitability_assessment")
            ops["failed"].append("suitability")
            ops["skipped"].extend(op for op in ops["requested"] if op not in ("validation", "suitability"))
            return AnalysisResponse(
                request_id=req_id,
                mode=req.mode,
                status="failed",
                device_used=device.type,
                is_synthetic_test_input=req.is_synthetic_test_input,
                unvalidated_research_output=True,
                validation=validation,
                suitability=SuitabilityResult(
                    outcome=SuitabilityOutcome.REJECTED,
                    permitted_to_proceed=False,
                    assessment_method=getattr(
                        getattr(self.suitability_assessor, "content_verifier", None),
                        "method_name",
                        "suitability_assessment_error",
                    ),
                    reasons=[f"Suitability assessment failed: {err_msg}"],
                    radiographic_verification_status="SUITABILITY_ASSESSMENT_ERROR",
                ),
                operations_summary=ops,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                errors=[f"suitability: {err_msg}"],
            )
        ops["executed"].append("suitability")
        _emit("Examining lung regions" if req.run_segmentation else "Analyzing the image", 15, 0, 0)
        # The caller must have verified the exact supplied input as a frontal CXR
        # (or explicitly supplied a controlled synthetic test fixture). Do not expose
        # this argument as a client-controlled API or AnalysisRequest field.
        seg_bundle: SegmentationBundle | None = None
        if (suitability.outcome == SuitabilityOutcome.REJECTED
                or suitability.radiographic_verification_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED"):
            suitability.permitted_to_proceed = False
        elif trusted_reviewed_input is True:
            if suitability.outcome == SuitabilityOutcome.UNCERTAIN:
                suitability.permitted_to_proceed = bool(
                    suitability.permitted_to_proceed and self.config.allow_uncertain_inputs
                )
                if suitability.permitted_to_proceed:
                    suitability.reasons.append("Trusted caller confirmed input for controlled research only.")
        elif auto_validated_input is True:
            frontal_score = (
                suitability.verifier_scores.get("uncalibrated_frontal_score")
                if suitability.verifier_scores
                else None
            )
            if frontal_score is None or frontal_score < 0.85:
                suitability.permitted_to_proceed = False
                suitability.reasons.append(
                    f"Automatic validation gate failed: frontal view score ({frontal_score}) below 0.85."
                )
            else:
                seg_bundle = self.segmenter.segment(
                    original_img,
                    save_artifacts=req.save_artifacts if req.run_segmentation else False,
                    artifact_prefix=req_id,
                )
                lung_ok, lung_reasons, _ = self._check_bilateral_lung_gate(seg_bundle)
                if lung_ok:
                    suitability.outcome = SuitabilityOutcome.ACCEPTED
                    suitability.permitted_to_proceed = True
                    suitability.assessment_method = self.AUTO_VALIDATION_METHOD
                    suitability.radiographic_verification_status = "AUTO_ACCEPTED_MULTI_GATE_POLICY"
                    suitability.reasons.append(
                        f"Passed unified server-side automatic validation policy ({self.AUTO_VALIDATION_METHOD} {self.AUTO_VALIDATION_POLICY_VERSION})."
                    )
                else:
                    suitability.permitted_to_proceed = False
                    suitability.reasons.extend(lung_reasons)
        else:
            suitability.permitted_to_proceed = False
            suitability.reasons.append("Trusted per-image frontal chest radiograph confirmation is required.")
        unvalidated_research = True

        if not suitability.permitted_to_proceed:
            ops["failed"].append("suitability_gate")
            ops["skipped"].extend(op for op in ops["requested"] if op not in ("validation", "suitability"))
            reason = "; ".join(suitability.reasons) or f"Input suitability outcome is {suitability.outcome.value}."
            logger.warning("Suitability gate blocked inference (%s): %s", suitability.outcome.value, reason)
            user_err = (
                "Automatic X-ray verification is currently unavailable. Please try again shortly."
                if suitability.radiographic_verification_status == "VERIFIER_UNAVAILABLE_FAIL_CLOSED"
                else "This image could not be verified as a valid frontal chest X-ray for automated analysis. Please upload a clear frontal chest radiograph in JPEG or PNG format."
            )
            return AnalysisResponse(
                request_id=req_id,
                mode=req.mode,
                status="failed",
                device_used=device.type,
                is_synthetic_test_input=req.is_synthetic_test_input,
                unvalidated_research_output=True,
                validation=validation,
                suitability=suitability,
                operations_summary=ops,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                errors=[user_err],
            )

        if suitability.outcome == SuitabilityOutcome.UNCERTAIN:
            warnings.append(
                "Input suitability is UNCERTAIN; trusted caller confirmation permits controlled research inference (unvalidated output)."
            )

        # 3. Lung segmentation & quality gating
        if req.run_segmentation:
            if seg_bundle is None:
                seg_bundle = self.segmenter.segment(
                    original_img,
                    save_artifacts=req.save_artifacts,
                    artifact_prefix=req_id,
                )
            seg_result = seg_bundle.result
            if seg_result.status == "success":
                ops["executed"].append("segmentation")
            elif seg_result.status == "degraded":
                ops["failed"].append("segmentation_quality_gate")
                warnings.append(f"Segmentation degraded: {seg_result.error}")
            else:
                ops["failed"].append("segmentation")
                errors.append(f"segmentation: {seg_result.error}")
        else:
            seg_result = SegmentationResult(
                status="skipped",
                original_size=original_img.size,
            )
            ops["skipped"].append("segmentation")

        _emit("Analyzing the image", 25, 0, 0)

        # Classification input & segmentation gating
        classifier_pil = original_img
        used_lung_focused = False
        actual_input_used = "original_image"
        seg_fallback_applied = False

        if req.use_lung_focused_input:
            if (
                seg_bundle is not None
                and seg_bundle.result.status == "success"
                and seg_bundle.lung_focused_image is not None
            ):
                classifier_pil = seg_bundle.lung_focused_image
                used_lung_focused = True
                actual_input_used = "lung_focused_image"
            elif self.config.segmentation_fallback_policy == "fallback_to_original":
                seg_fallback_applied = True
                actual_input_used = "original_image_fallback"
                warnings.append(
                    f"Lung-focused input was requested but segmentation status='{seg_result.status}'; "
                    "explicitly fell back to original image per server policy."
                )
            else:
                blocked_msg = (
                    f"Lung-focused classification requires valid segmentation, but segmentation "
                    f"status is '{seg_result.status}'."
                )
                errors.append(blocked_msg)
                for m in requested_models:
                    ops["failed"].append(f"classification:{m}")
                    for t in req.explanations:
                        ops["skipped"].append(f"xai:{m}:{t.value}")
                return AnalysisResponse(
                    request_id=req_id,
                    mode=req.mode,
                    status="failed",
                    device_used=device.type,
                    is_synthetic_test_input=req.is_synthetic_test_input,
                    unvalidated_research_output=unvalidated_research,
                    validation=validation,
                    suitability=suitability,
                    segmentation=seg_result,
                    segmentation_fallback_applied=False,
                    operations_summary=ops,
                    total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    errors=errors,
                    warnings=warnings,
                )

        # 4. Sequential memory-efficient classification & per-model XAI execution
        predictions: dict[str, ModelPrediction] = {}
        explanations: list[ExplanationResult] = []
        techniques = list(req.explanations)
        first_proxy_candidate: tuple[ExplanationResult, np.ndarray, SpatialTransform] | None = None

        total_models = max(1, len(requested_models))
        total_xai = max(1, len(requested_models) * len(techniques))
        models_done_count = 0
        xai_done_count = 0
        xai_step_attempts = 0
        primary_mid_for_extent = (
            req.primary_model_id.value
            if req.primary_model_id.value in requested_models
            else requested_models[0]
        )
        pneumonia_gradcam_sink: list[tuple[np.ndarray, SpatialTransform, str]] = []

        def _on_xai_step(ok: bool) -> None:
            nonlocal xai_done_count, xai_step_attempts
            xai_step_attempts += 1
            if ok:
                xai_done_count += 1
            pct = 25 + int(round((xai_step_attempts / total_xai) * 65))
            _emit("Generating visual explanations", min(90, pct), models_done_count, xai_done_count)

        for model_id in requested_models:
            (
                pred,
                model_exps,
                proxy_cand,
                m_errs,
                m_warns,
                m_exec,
                m_fail,
                m_skip,
            ) = self._execute_single_model(
                model_id=model_id,
                classifier_pil=classifier_pil,
                original_img=original_img,
                validation=validation,
                used_lung_focused=used_lung_focused,
                actual_input_used=actual_input_used,
                techniques=techniques,
                req=req,
                budget=budget,
                req_id=req_id,
                capture_proxy_candidate=(req.compute_attribution_proxy and first_proxy_candidate is None),
                seg_bundle=seg_bundle,
                on_explanation_step=_on_xai_step,
                pneumonia_gradcam_sink=(
                    pneumonia_gradcam_sink
                    if (
                        req.mode in (AnalysisMode.DETAILED, AnalysisMode.COMPARATIVE, AnalysisMode.DEEP)
                        and model_id == primary_mid_for_extent
                    )
                    else None
                ),
            )
            predictions[model_id] = pred
            explanations.extend(model_exps)
            if pred.status == "success":
                models_done_count += 1
            if not techniques:
                pct = 25 + int(round((models_done_count / total_models) * 65))
                _emit("Analyzing the image", min(90, pct), models_done_count, xai_done_count)
            if first_proxy_candidate is None and proxy_cand is not None:
                first_proxy_candidate = proxy_cand
            errors.extend(m_errs)
            warnings.extend(m_warns)
            ops["executed"].extend(m_exec)
            ops["failed"].extend(m_fail)
            ops["skipped"].extend(m_skip)

            if not self.config.cache_models or self.config.max_cached_models == 0:
                gc.collect()

        # 5. Cross-model comparison
        comparison = None
        if req.mode in (AnalysisMode.COMPARATIVE, AnalysisMode.DEEP) or len(requested_models) > 1:
            comparison = compare_predictions(requested_models, predictions)

        # 6. Experimental severity assessment (gated by segmentation quality)
        severity: SeverityResult | None = None
        if req.mode in (AnalysisMode.DETAILED, AnalysisMode.COMPARATIVE, AnalysisMode.DEEP):
            combined_mask = (
                seg_bundle.combined_mask
                if (seg_bundle is not None and seg_result.status == "success")
                else None
            )
            proxy_res = None
            if req.compute_attribution_proxy:
                if combined_mask is None:
                    ops["skipped"].append("attribution_proxy")
                    warnings.append(
                        f"Experimental attribution coverage proxy unavailable: valid lung segmentation mask required (segmentation_status='{seg_result.status}')."
                    )
                elif first_proxy_candidate is None:
                    ops["skipped"].append("attribution_proxy")
                    warnings.append(
                        "Experimental attribution coverage proxy unavailable: no successful XAI explanation was generated."
                    )
                else:
                    c_exp, c_raw, c_tf = first_proxy_candidate
                    try:
                        proxy_res = compute_attribution_coverage_proxy(
                            combined_lung_mask=combined_mask,
                            raw_attribution_map=c_raw,
                            transform=c_tf,
                            model_id=c_exp.model_id,
                            technique=c_exp.technique,
                            target_class=c_exp.explained_target_class,
                            threshold=req.attribution_proxy_threshold,
                        )
                        ops["executed"].append("attribution_proxy")
                    except Exception as proxy_exc:
                        proxy_err = sanitize_error_message(proxy_exc, "attribution_proxy")
                        ops["failed"].append("attribution_proxy")
                        errors.append(f"attribution_proxy: {proxy_err}")
                        warnings.append(
                            "Experimental attribution coverage proxy failed and was omitted from severity output."
                        )
                    finally:
                        c_raw = None
                        first_proxy_candidate = None
            else:
                first_proxy_candidate = None

            try:
                if isinstance(self.severity_assessor, ExperimentalAffectedAreaAssessor):
                    severity = self.severity_assessor.evaluate(
                        combined_lung_mask=combined_mask,
                        candidate_region_mask=candidate_region_mask,
                        candidate_mask_source=candidate_mask_source,
                        segmentation_status=seg_result.status,
                        attribution_proxy=proxy_res,
                        lung_coordinate_frame="original_normalized_image",
                        candidate_coordinate_frame=candidate_coordinate_frame,
                    )
                else:
                    severity = self.severity_assessor.evaluate(
                        combined_lung_mask=combined_mask,
                        candidate_region_mask=candidate_region_mask,
                        candidate_mask_source=candidate_mask_source,
                        segmentation_status=seg_result.status,
                    )
            except Exception as sev_exc:
                sev_err = sanitize_error_message(sev_exc, "severity_assessment")
                severity = SeverityResult(
                    status="failed",
                    experimental=True,
                    methodology=getattr(self.severity_assessor, "name", "experimental_lung_coverage_v1"),
                    methodology_verified=bool(getattr(self.severity_assessor, "verified", False)),
                    severity_category="UNAVAILABLE_EXPERIMENTAL",
                    candidate_mask_source=candidate_mask_source,
                    attribution_proxy=proxy_res,
                    error=sev_err,
                )

            if severity.status == "failed":
                ops["failed"].append("severity")
                if severity.error:
                    errors.append(f"severity: {severity.error}")
            elif severity.status == "unavailable":
                ops["skipped"].append("severity")
            else:
                ops["executed"].append("severity")

            # Compute automatic experimental RALE-inspired attribution extent (0-16)
            p_raw_map, p_tf, p_target = (
                pneumonia_gradcam_sink[0] if pneumonia_gradcam_sink else (None, None, "PNEUMONIA")
            )
            rale_extent = compute_rale_inspired_attribution_extent(
                left_mask=seg_bundle.left_mask if seg_bundle is not None else None,
                right_mask=seg_bundle.right_mask if seg_bundle is not None else None,
                raw_attribution_map=p_raw_map,
                transform=p_tf,
                model_id=primary_mid_for_extent,
                explained_target_class=p_target,
                segmentation_status=seg_result.status,
                threshold=req.attribution_proxy_threshold,
                model_disagreement_present=bool(comparison and comparison.unanimous_agreement is False),
            )
            pneumonia_gradcam_sink.clear()
            severity.rale_inspired_extent = rale_extent
            if rale_extent.status == "success" and rale_extent.total_extent_score is not None:
                severity.rale_inspired_score_out_of_16 = float(rale_extent.total_extent_score)
                ops["executed"].append("rale_inspired_extent")
            else:
                ops["skipped"].append("rale_inspired_extent")

        # 7. Overall response status
        success_count = sum(1 for p in predictions.values() if p.status == "success")
        if success_count == 0:
            overall_status = "failed"
        elif errors or seg_result.status == "degraded":
            overall_status = "partial_success"
        else:
            overall_status = "success"

        return AnalysisResponse(
            request_id=req_id,
            mode=req.mode,
            status=overall_status,
            device_used=device.type,
            is_synthetic_test_input=req.is_synthetic_test_input,
            unvalidated_research_output=unvalidated_research,
            validation=validation,
            suitability=suitability,
            segmentation=seg_result,
            segmentation_fallback_applied=seg_fallback_applied,
            predictions=predictions,
            comparison=comparison,
            explanations=explanations,
            severity=severity,
            operations_summary=ops,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            errors=errors,
            warnings=warnings,
        )
