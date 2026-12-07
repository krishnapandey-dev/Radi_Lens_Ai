"""FastAPI v1 endpoints for RadiLens Core AI Backend."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.api.config import ApiSettings
from backend.api.schemas import (
    AnalysisJobResponse,
    AnalysisSubmitRequest,
    ArtifactManifestResponse,
    CapabilitiesResponse,
    HealthResponse,
    ModelMetadataItem,
    OperatorReviewRequest,
    PublicUploadResponse,
)
from backend.api.security import get_api_settings, is_path_within, require_operator_access
from backend.api.storage import StateRepository, StoredUploadRecord
from backend.api.worker import InferenceWorker, QueueFullError, QueuedInferenceTask
from backend.ml.architectures import resolve_device
from backend.ml.security import (
    ResourceBudgetError,
    resolve_requested_models,
    sanitize_error_message,
    validate_request_budget,
)
from backend.ml.validation import validate_and_load_image
from backend.schemas import AnalysisMode, AnalysisRequest, XAITechnique

router = APIRouter()


def _get_store(request: Request) -> StateRepository:
    return request.app.state.store


def _get_worker(request: Request) -> InferenceWorker:
    return request.app.state.worker


def _get_pipeline(request: Request):
    return request.app.state.pipeline


def _build_model_metadata(pipeline, model_id: str) -> ModelMetadataItem:
    reg = pipeline.registry.get_registration(model_id)
    ckpt_path = Path(pipeline.config.models_dir) / reg.checkpoint_filename
    return ModelMetadataItem(
        model_id=reg.model_id,
        display_name=reg.display_name,
        architecture_label=reg.display_name,
        checkpoint_available=ckpt_path.is_file(),
        expected_sha256=reg.expected_sha256,
        default_threshold=reg.default_threshold,
        model_version=reg.model_version,
        preprocessing=reg.preprocessing,
        timm_model_name=reg.timm_model_name,
        parameter_count=None,
        input_size=reg.preprocessing.input_size[0],
        metadata_source="ModelRegistry (weights not loaded at startup)",
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def get_health(
    request: Request,
    settings: ApiSettings = Depends(get_api_settings),
) -> HealthResponse:
    pipeline = _get_pipeline(request)
    worker = _get_worker(request)
    device = resolve_device(pipeline.config.device_preference).type
    return HealthResponse(
        status="ok" if worker.is_alive else "degraded",
        service=settings.service_name,
        version=settings.service_version,
        device=device,
        queue_depth=worker.queue_depth,
        max_queue_depth=settings.max_queued_jobs,
        worker_alive=worker.is_alive,
        models_registered=len(pipeline.registry.supported_models),
    )


@router.get("/models", response_model=list[ModelMetadataItem], tags=["Models"])
def list_models(request: Request) -> list[ModelMetadataItem]:
    pipeline = _get_pipeline(request)
    return [
        _build_model_metadata(pipeline, mid) for mid in pipeline.registry.supported_models
    ]


@router.get("/models/{model_id}", response_model=ModelMetadataItem, tags=["Models"])
def get_model(model_id: str, request: Request) -> ModelMetadataItem:
    pipeline = _get_pipeline(request)
    if model_id not in pipeline.registry.supported_models:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown model_id '{model_id}'.",
        )
    return _build_model_metadata(pipeline, model_id)


@router.get("/capabilities", response_model=CapabilitiesResponse, tags=["System"])
def get_capabilities(request: Request) -> CapabilitiesResponse:
    pipeline = _get_pipeline(request)
    cfg = pipeline.config
    return CapabilitiesResponse(
        modes=[m.value for m in AnalysisMode],
        models=list(pipeline.registry.supported_models),
        xai_methods=[x.value for x in XAITechnique],
        limits={
            "max_image_bytes": cfg.max_image_bytes,
            "max_image_width": cfg.max_image_width,
            "max_image_height": cfg.max_image_height,
            "max_image_pixels": cfg.max_image_pixels,
            "max_selected_models": cfg.max_selected_models,
            "max_explanation_combinations": cfg.max_explanation_combinations,
            "max_estimated_xai_workload_units": cfg.max_estimated_xai_workload_units,
            "min_lime_samples": cfg.min_lime_samples,
            "max_lime_samples": cfg.max_lime_samples,
            "default_lime_samples": cfg.lime_num_samples,
            "min_shap_evals": cfg.min_shap_evals,
            "max_shap_evals": cfg.max_shap_evals,
            "default_shap_evals": cfg.shap_max_evals,
            "allow_uncertain_inputs": cfg.allow_uncertain_inputs,
            "allow_preprocessing_override": cfg.allow_preprocessing_override,
        },
    )


@router.post(
    "/uploads",
    response_model=PublicUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Uploads"],
)
async def create_upload(
    request: Request,
    file: UploadFile = File(...),
    _operator: str = Depends(require_operator_access),
    settings: ApiSettings = Depends(get_api_settings),
) -> PublicUploadResponse:
    pipeline = _get_pipeline(request)
    store = _get_store(request)
    cfg = pipeline.config

    # Stream file in bounded chunks so Content-Length cannot bypass server limits.
    max_bytes = cfg.max_image_bytes
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    await file.close()

    raw_bytes = b"".join(chunks)
    validation, decoded_img = validate_and_load_image(raw_bytes, config=cfg)
    if decoded_img is not None:
        decoded_img.close()

    if not validation.valid or not validation.detected_format:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation.error or "Uploaded image failed validation.",
        )

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    upload_id = f"upl_{uuid.uuid4().hex[:12]}"
    ext = "jpg" if validation.detected_format == "JPEG" else "png"

    uploads_dir = Path(settings.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    stored_path = uploads_dir / f"{upload_id}.{ext}"
    if not is_path_within(stored_path, uploads_dir):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to resolve private upload destination.",
        )
    stored_path.write_bytes(raw_bytes)

    record = StoredUploadRecord(
        upload_id=upload_id,
        original_filename=Path(file.filename or f"{upload_id}.{ext}").name,
        stored_path=stored_path,
        detected_format=validation.detected_format,
        width=validation.encoded_width or 0,
        height=validation.encoded_height or 0,
        size_bytes=validation.file_size_bytes or len(raw_bytes),
        sha256=sha256,
        review_status="pending_review",
    )
    store.save_upload(record)
    return record.to_public(settings.api_prefix)


@router.get("/uploads/{upload_id}", response_model=PublicUploadResponse, tags=["Uploads"])
def get_upload(
    upload_id: str,
    request: Request,
    _operator: str = Depends(require_operator_access),
    settings: ApiSettings = Depends(get_api_settings),
) -> PublicUploadResponse:
    record = _get_store(request).get_upload(upload_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{upload_id}' was not found.",
        )
    return record.to_public(settings.api_prefix)


@router.get("/uploads/{upload_id}/image", tags=["Uploads"])
def get_upload_image(
    upload_id: str,
    request: Request,
    _operator: str = Depends(require_operator_access),
    settings: ApiSettings = Depends(get_api_settings),
) -> FileResponse:
    record = _get_store(request).get_upload(upload_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{upload_id}' was not found.",
        )
    if not is_path_within(record.stored_path, settings.uploads_dir) or not record.stored_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stored image for upload '{upload_id}' is unavailable.",
        )
    media_type = "image/jpeg" if record.detected_format == "JPEG" else "image/png"
    return FileResponse(path=record.stored_path, media_type=media_type)


@router.post(
    "/operator/uploads/{upload_id}/review",
    response_model=PublicUploadResponse,
    tags=["Operator Review"],
)
def review_upload(
    upload_id: str,
    payload: OperatorReviewRequest,
    request: Request,
    _operator: str = Depends(require_operator_access),
    settings: ApiSettings = Depends(get_api_settings),
) -> PublicUploadResponse:
    store = _get_store(request)
    try:
        updated = store.set_upload_review(
            upload_id=upload_id,
            decision=payload.decision,
            expected_sha256=payload.expected_sha256,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=sanitize_error_message(exc, "operator_review"),
        ) from exc

    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{upload_id}' was not found.",
        )
    return updated.to_public(settings.api_prefix)


@router.post(
    "/analyses",
    response_model=AnalysisJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Analyses"],
)
def submit_analysis(
    payload: AnalysisSubmitRequest,
    request: Request,
    _operator: str = Depends(require_operator_access),
) -> AnalysisJobResponse:
    store = _get_store(request)
    pipeline = _get_pipeline(request)
    worker = _get_worker(request)

    upload = store.get_upload(payload.upload_id)
    if upload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{payload.upload_id}' was not found.",
        )

    if upload.review_status != "approved" or upload.reviewed_sha256 != upload.sha256:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Upload '{payload.upload_id}' has review_status='{upload.review_status}'. "
                "Trusted operator approval bound to the exact SHA-256 digest is required before inference."
            ),
        )

    try:
        engine_req = AnalysisRequest(
            mode=payload.mode,
            model_ids=payload.model_ids,
            primary_model_id=payload.primary_model_id,
            explanations=payload.explanations,
            run_segmentation=payload.run_segmentation,
            use_lung_focused_input=payload.use_lung_focused_input,
            target_class_index=payload.target_class_index,
            save_artifacts=payload.save_artifacts,
            compute_attribution_proxy=payload.compute_attribution_proxy,
            attribution_proxy_threshold=payload.attribution_proxy_threshold,
            lime_num_samples=payload.lime_num_samples,
            lime_batch_size=payload.lime_batch_size,
            shap_max_evals=payload.shap_max_evals,
            shap_batch_size=payload.shap_batch_size,
        )
        requested_models = resolve_requested_models(engine_req, pipeline.registry.supported_models)
        expected_sizes = {
            mid: pipeline.registry.get_registration(mid).preprocessing.input_size
            for mid in requested_models
        }
        validate_request_budget(
            engine_req,
            pipeline.config,
            pipeline.registry.supported_models,
            expected_input_sizes=expected_sizes,
        )
    except (ValidationError, ResourceBudgetError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=sanitize_error_message(exc, "analysis_request"),
        ) from exc

    analysis_id = f"anl_{uuid.uuid4().hex[:12]}"
    job = AnalysisJobResponse(
        analysis_id=analysis_id,
        upload_id=upload.upload_id,
        job_status="queued",
    )
    store.create_job(job)

    try:
        worker.submit(
            QueuedInferenceTask(
                analysis_id=analysis_id,
                upload_id=upload.upload_id,
                request=engine_req,
            )
        )
    except QueueFullError as exc:
        store.update_job(analysis_id, job_status="failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc

    return job


@router.get("/analyses/{analysis_id}", response_model=AnalysisJobResponse, tags=["Analyses"])
def get_analysis(
    analysis_id: str,
    request: Request,
    _operator: str = Depends(require_operator_access),
) -> AnalysisJobResponse:
    job = _get_store(request).get_job(analysis_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis job '{analysis_id}' was not found.",
        )
    return job


@router.get(
    "/analyses/{analysis_id}/artifacts",
    response_model=ArtifactManifestResponse,
    tags=["Artifacts"],
)
def list_analysis_artifacts(
    analysis_id: str,
    request: Request,
    _operator: str = Depends(require_operator_access),
) -> ArtifactManifestResponse:
    store = _get_store(request)
    if store.get_job(analysis_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis job '{analysis_id}' was not found.",
        )
    records = store.get_artifacts(analysis_id)
    return ArtifactManifestResponse(
        analysis_id=analysis_id,
        artifacts=[r.item for r in records],
    )


@router.get("/analyses/{analysis_id}/artifacts/{artifact_id}", tags=["Artifacts"])
def get_analysis_artifact(
    analysis_id: str,
    artifact_id: str,
    request: Request,
    _operator: str = Depends(require_operator_access),
) -> FileResponse:
    store = _get_store(request)
    pipeline = _get_pipeline(request)
    if store.get_job(analysis_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis job '{analysis_id}' was not found.",
        )
    record = store.get_artifact(analysis_id, artifact_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact_id}' was not found for analysis '{analysis_id}'.",
        )
    outputs_root = Path(pipeline.config.outputs_dir)
    if not is_path_within(record.file_path, outputs_root) or not record.file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact_id}' is unavailable on disk.",
        )
    return FileResponse(path=record.file_path, media_type=record.item.media_type)
