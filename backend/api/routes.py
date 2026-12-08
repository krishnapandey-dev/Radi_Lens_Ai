"""FastAPI v1 endpoints for RadiLens Core AI, R2 Storage, and User-Isolated SaaS services."""

from __future__ import annotations

from dataclasses import replace
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
from typing import Literal
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from backend.api.analytics import (
    build_research_export_spool,
    compute_analytics_summary,
    compute_dashboard_summary,
    compute_storage_usage,
)
from backend.api.config import ApiSettings
from backend.api.object_storage import (
    ObjectNotFoundError,
    ObjectStorage,
    ObjectStorageError,
    StorageQuotaExceededError,
    StorageQuotaManager,
    build_report_key,
    build_upload_key,
    drain_pending_object_deletions,
    safe_delete_object_or_enqueue,
)
from backend.api.pdf_reports import generate_analysis_pdf_report
from backend.api.schemas import (
    AnalyticsResponse,
    AnalysisJobResponse,
    AnalysisSubmitRequest,
    ArtifactManifestResponse,
    AuthMeResponse,
    CapabilitiesResponse,
    DashboardResponse,
    HealthResponse,
    ModelMetadataItem,
    NotificationListResponse,
    NotificationRecord,
    NotificationUpdateRequest,
    OnboardingRequest,
    OperatorReviewRequest,
    PaginatedActivityResponse,
    PaginatedAnalysesResponse,
    PaginatedPatientsResponse,
    PaginatedReportsResponse,
    PatientCreateRequest,
    PatientRecord,
    PatientUpdateRequest,
    PublicUploadResponse,
    ReportCreateRequest,
    ReportRecord,
    SettingsState,
    SettingsUpdateRequest,
    StorageUsageResponse,
)
from backend.api.security import (
    AuthenticatedUser,
    get_api_settings,
    require_authenticated_user,
    require_trusted_reviewer,
)
from backend.api.storage import (
    PatientConflictError,
    StateRepository,
    StoredArtifactRecord,
    StoredReportRecord,
    StoredUploadRecord,
    UploadConflictError,
)
from backend.api.worker import InferenceWorker, QueueFullError, QueuedInferenceTask
from backend.ml.security import (
    ResourceBudgetError,
    resolve_requested_models,
    sanitize_error_message,
    validate_request_budget,
)
from backend.ml.validation import validate_and_load_image
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique

router = APIRouter()


def _get_store(request: Request) -> StateRepository:
    return request.app.state.store


def _get_worker(request: Request) -> InferenceWorker:
    return request.app.state.worker


def _get_pipeline(request: Request):
    return request.app.state.pipeline


def _get_storage(request: Request) -> ObjectStorage:
    return request.app.state.storage


def _get_quota(request: Request) -> StorageQuotaManager:
    return request.app.state.quota


def _build_model_metadata(pipeline, model_id: str) -> ModelMetadataItem:
    reg = pipeline.registry.get_registration(model_id)
    ckpt_path = Path(pipeline.config.models_dir) / reg.checkpoint_filename
    is_remote = bool(getattr(pipeline, "is_remote", False))
    return ModelMetadataItem(
        model_id=reg.model_id,
        display_name=reg.display_name,
        architecture_label=reg.display_name,
        checkpoint_available=True if is_remote else ckpt_path.is_file(),
        expected_sha256=reg.expected_sha256,
        default_threshold=reg.default_threshold,
        model_version=reg.model_version,
        preprocessing=reg.preprocessing,
        timm_model_name=reg.timm_model_name,
        parameter_count=None,
        input_size=reg.preprocessing.input_size[0],
        metadata_source=(
            getattr(pipeline, "metadata_source", "RemoteHuggingFaceSpace (Krishnap07/radilens-inference)")
            if is_remote
            else "ModelRegistry (weights not loaded at startup)"
        ),
    )


def _filter_and_paginate_jobs(
    jobs: list[AnalysisJobResponse],
    *,
    q: str | None = None,
    mode: AnalysisMode | None = None,
    model_id: str | None = None,
    xai_technique: XAITechnique | None = None,
    predicted_class: Literal["PNEUMONIA", "NORMAL", "BLOCKED"] | None = None,
    linkage: Literal["linked", "standalone"] | None = None,
    job_status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> PaginatedAnalysesResponse:
    query_lc = (q or "").strip().lower()
    matched: list[AnalysisJobResponse] = []
    for job in jobs:
        if query_lc:
            in_anl = query_lc in job.analysis_id.lower()
            in_pat = bool(job.patient_id and query_lc in job.patient_id.lower())
            if not (in_anl or in_pat):
                continue

        if mode is not None and job.request_config.get("mode") != mode.value:
            continue

        if job_status is not None and job.job_status != job_status:
            continue

        day = job.submitted_at[:10]
        if date_from and day < date_from[:10]:
            continue
        if date_to and day > date_to[:10]:
            continue

        if linkage == "linked" and not job.patient_id:
            continue
        if linkage == "standalone" and job.patient_id:
            continue

        if model_id is not None:
            res_models = set(job.result.predictions.keys()) if job.result else set()
            req_models = set(job.request_config.get("model_ids") or [])
            if job.request_config.get("primary_model_id"):
                req_models.add(job.request_config["primary_model_id"])
            if model_id not in res_models and model_id not in req_models:
                continue

        if xai_technique is not None:
            res_xai = (
                {
                    e.technique.value if hasattr(e.technique, "value") else str(e.technique)
                    for e in job.result.explanations
                }
                if job.result
                else set()
            )
            req_xai = set(job.request_config.get("explanations") or [])
            if xai_technique.value not in res_xai and xai_technique.value not in req_xai:
                continue

        if predicted_class is not None:
            if predicted_class == "BLOCKED":
                has_preds = bool(job.result and job.result.predictions)
                if job.job_status != "failed" and has_preds:
                    continue
            else:
                if not job.result or not any(
                    p.predicted_class == predicted_class for p in job.result.predictions.values()
                ):
                    continue

        matched.append(job)

    total = len(matched)
    return PaginatedAnalysesResponse(
        items=matched[offset : offset + limit],
        total=total,
        limit=limit,
        offset=offset,
    )


# ---------------------------------------------------------------------------
# Public System & Capabilities
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["System"])
def get_health(
    request: Request,
    settings: ApiSettings = Depends(get_api_settings),
) -> HealthResponse:
    pipeline = _get_pipeline(request)
    worker = _get_worker(request)
    store = _get_store(request)
    storage = _get_storage(request)
    device = getattr(pipeline, "runtime_device", None)
    if device is None:
        from backend.ml.architectures import resolve_device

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
        persistence_mode=store.persistence_mode,
        storage_provider=storage.provider_name,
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


# ---------------------------------------------------------------------------
# Authenticated Identity & Onboarding
# ---------------------------------------------------------------------------


@router.get("/auth/me", response_model=AuthMeResponse, tags=["Authentication"])
def get_auth_me(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> AuthMeResponse:
    prof = _get_store(request).get_user_profile(current_user.user_id) or {}
    return AuthMeResponse(
        user_id=current_user.user_id,
        email=current_user.email,
        display_name=prof.get("display_name") or current_user.email.split("@")[0],
        institution=prof.get("institution") or "",
        research_role=prof.get("research_role") or "",
        is_reviewer=current_user.is_reviewer,
        onboarded_at=prof.get("onboarded_at"),
        auth_source=current_user.auth_source,
    )


@router.post("/auth/onboarding", response_model=AuthMeResponse, tags=["Authentication"])
def complete_onboarding(
    payload: OnboardingRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> AuthMeResponse:
    prof = _get_store(request).complete_onboarding(
        current_user.user_id,
        display_name=payload.display_name,
        institution=payload.institution,
        research_role=payload.research_role,
    )
    return AuthMeResponse(
        user_id=current_user.user_id,
        email=current_user.email,
        display_name=prof["display_name"],
        institution=prof["institution"],
        research_role=prof["research_role"],
        is_reviewer=current_user.is_reviewer,
        onboarded_at=prof.get("onboarded_at"),
        auth_source=current_user.auth_source,
    )


# ---------------------------------------------------------------------------
# Uploads & Trusted Reviewer Gating
# ---------------------------------------------------------------------------


@router.post(
    "/uploads",
    response_model=PublicUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Uploads"],
)
async def create_upload(
    request: Request,
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> PublicUploadResponse:
    pipeline = _get_pipeline(request)
    store = _get_store(request)
    storage = _get_storage(request)
    quota = _get_quota(request)
    cfg = pipeline.config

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

    if not validation.valid or not validation.detected_format:
        if decoded_img is not None:
            decoded_img.close()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation.error or "Please upload a valid, uncorrupted JPEG or PNG chest X-ray image.",
        )

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    review_status = "pending_review"
    reviewed_sha256: str | None = None
    reviewer_note: str | None = None
    validation_source = "pending"
    validation_method: str | None = None
    validation_policy_version: str | None = None

    try:
        if decoded_img is not None and hasattr(pipeline, "validate_uploaded_image"):
            if getattr(pipeline, "is_remote", False):
                auto_decision = pipeline.validate_uploaded_image(
                    decoded_img, sha256=sha256, raw_bytes=raw_bytes
                )
            else:
                auto_decision = pipeline.validate_uploaded_image(decoded_img, sha256=sha256)
            if not auto_decision.accepted:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=auto_decision.user_message,
                )
            review_status = auto_decision.review_status
            reviewed_sha256 = auto_decision.validated_sha256
            reviewer_note = auto_decision.user_message
            validation_source = auto_decision.validation_source
            validation_method = auto_decision.method
            validation_policy_version = auto_decision.policy_version
    finally:
        if decoded_img is not None:
            decoded_img.close()

    upload_id = f"upl_{uuid.uuid4().hex[:12]}"
    ext = "jpg" if validation.detected_format == "JPEG" else "png"
    media_type = "image/jpeg" if validation.detected_format == "JPEG" else "image/png"
    object_key = build_upload_key(current_user.user_id, upload_id, ext)

    try:
        with quota.reserve(store, current_user.user_id, len(raw_bytes)):
            storage.put_bytes(object_key, raw_bytes, content_type=media_type)
            record = StoredUploadRecord(
                upload_id=upload_id,
                user_id=current_user.user_id,
                original_filename=Path(file.filename or f"{upload_id}.{ext}").name,
                stored_path=Path(object_key),
                storage_provider=storage.provider_name,
                detected_format=validation.detected_format,
                width=validation.encoded_width or 0,
                height=validation.encoded_height or 0,
                size_bytes=validation.file_size_bytes or len(raw_bytes),
                sha256=sha256,
                content_type=media_type,
                review_status=review_status,  # type: ignore[arg-type]
                reviewed_sha256=reviewed_sha256,
                reviewer_note=reviewer_note,
                validation_source=validation_source,  # type: ignore[arg-type]
                validation_method=validation_method,
                validation_policy_version=validation_policy_version,
            )
            try:
                store.save_upload(current_user.user_id, record)
            except Exception:
                # Roll back stored binary (or enqueue recovery if delete fails)
                safe_delete_object_or_enqueue(
                    store,
                    storage,
                    object_key,
                    reason="upload_metadata_rollback",
                )
                raise
    except StorageQuotaExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error_message(exc, "upload_storage"),
        ) from exc

    return record.to_public(settings.api_prefix)


@router.get("/uploads/{upload_id}", response_model=PublicUploadResponse, tags=["Uploads"])
def get_upload(
    upload_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> PublicUploadResponse:
    record = _get_store(request).get_upload(current_user.user_id, upload_id)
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
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> StreamingResponse:
    record = _get_store(request).get_upload(current_user.user_id, upload_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{upload_id}' was not found.",
        )
    storage = _get_storage(request)
    try:
        stream = storage.iter_stream(str(record.stored_path))
    except ObjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stored image for upload '{upload_id}' is unavailable.",
        ) from exc
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error_message(exc, "upload_stream"),
        ) from exc

    media_type = "image/jpeg" if record.detected_format == "JPEG" else "image/png"
    return StreamingResponse(
        stream,
        media_type=media_type,
        headers={"Cache-Control": "no-store, private", "Pragma": "no-cache"},
    )


@router.delete(
    "/uploads/{upload_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Uploads"],
)
def delete_upload(
    upload_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Response:
    store = _get_store(request)
    storage = _get_storage(request)
    try:
        removed = store.delete_upload(current_user.user_id, upload_id)
    except UploadConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if removed is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{upload_id}' was not found.",
        )
    try:
        storage.delete_object(str(removed.stored_path))
    except ObjectStorageError as exc:
        safe_delete_object_or_enqueue(
            store,
            storage,
            str(removed.stored_path),
            reason="upload_delete",
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upload metadata deleted, but object removal failed: {sanitize_error_message(exc, 'upload_delete')}",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/operator/uploads/pending",
    response_model=list[PublicUploadResponse],
    tags=["Operator Review"],
)
def list_pending_uploads_for_review(
    request: Request,
    limit: int = Query(default=25, ge=1, le=50),
    _reviewer: AuthenticatedUser = Depends(require_trusted_reviewer),
    settings: ApiSettings = Depends(get_api_settings),
) -> list[PublicUploadResponse]:
    store = _get_store(request)
    return [u.to_public(settings.api_prefix) for u in store.list_pending_uploads_for_review(limit=limit)]


@router.get(
    "/operator/uploads/{upload_id}/image",
    tags=["Operator Review"],
)
def get_pending_upload_image_for_review(
    upload_id: str,
    request: Request,
    _reviewer: AuthenticatedUser = Depends(require_trusted_reviewer),
) -> StreamingResponse:
    store = _get_store(request)
    storage = _get_storage(request)
    record = store.get_pending_upload_for_review(upload_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pending upload '{upload_id}' was not found.",
        )
    media_type = "image/jpeg" if record.detected_format == "JPEG" else "image/png"
    try:
        return StreamingResponse(
            storage.iter_stream(str(record.stored_path)),
            media_type=media_type,
            headers={"Cache-Control": "no-store, private", "Pragma": "no-cache"},
        )
    except ObjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored upload image object is missing.",
        ) from exc
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error_message(exc, "operator_upload_read"),
        ) from exc


@router.post(
    "/operator/uploads/{upload_id}/review",
    response_model=PublicUploadResponse,
    tags=["Operator Review"],
)
def review_upload(
    upload_id: str,
    payload: OperatorReviewRequest,
    request: Request,
    reviewer: AuthenticatedUser = Depends(require_trusted_reviewer),
    settings: ApiSettings = Depends(get_api_settings),
) -> PublicUploadResponse:
    store = _get_store(request)
    try:
        updated = store.set_upload_review(
            upload_id,
            reviewer_user_id=reviewer.user_id,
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


# ---------------------------------------------------------------------------
# Patients (User-Isolated Pseudonymous Cohorts)
# ---------------------------------------------------------------------------


@router.get("/patients", response_model=PaginatedPatientsResponse, tags=["Patients"])
def list_patients(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    q: str | None = Query(default=None),
    status_filter: Literal["Active", "Archived", "All"] = Query(default="All", alias="status"),
    sort_by: Literal["updated_at", "analysis_count", "patient_id"] = Query(default="updated_at"),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> PaginatedPatientsResponse:
    store = _get_store(request)
    query_lc = (q or "").strip().lower()
    items = []
    for p in store.list_patients(current_user.user_id):
        if status_filter != "All" and p.status != status_filter:
            continue
        if query_lc:
            haystack = f"{p.full_name or ''} {p.patient_id} {p.notes}".lower()
            if query_lc not in haystack:
                continue
        items.append(p)

    reverse = sort_order == "desc"
    if sort_by == "patient_id":
        items.sort(key=lambda p: p.patient_id, reverse=reverse)
    elif sort_by == "analysis_count":
        items.sort(key=lambda p: (p.analysis_count, p.updated_at), reverse=reverse)
    else:
        items.sort(key=lambda p: p.updated_at, reverse=reverse)

    total = len(items)
    return PaginatedPatientsResponse(
        items=items[offset : offset + limit],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/patients",
    response_model=PatientRecord,
    status_code=status.HTTP_201_CREATED,
    tags=["Patients"],
)
def create_patient(
    payload: PatientCreateRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> PatientRecord:
    store = _get_store(request)
    try:
        return store.create_patient(current_user.user_id, payload)
    except PatientConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get("/patients/{patient_id}", response_model=PatientRecord, tags=["Patients"])
def get_patient(
    patient_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> PatientRecord:
    patient = _get_store(request).get_patient(current_user.user_id, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' was not found.",
        )
    return patient


@router.patch("/patients/{patient_id}", response_model=PatientRecord, tags=["Patients"])
def update_patient(
    patient_id: str,
    payload: PatientUpdateRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> PatientRecord:
    updated = _get_store(request).update_patient(current_user.user_id, patient_id, payload)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' was not found.",
        )
    return updated


@router.delete(
    "/patients/{patient_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Patients"],
)
def delete_patient(
    patient_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Response:
    store = _get_store(request)
    try:
        deleted = store.delete_patient(current_user.user_id, patient_id)
    except PatientConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' was not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/patients/{patient_id}/analyses",
    response_model=PaginatedAnalysesResponse,
    tags=["Patients"],
)
def list_patient_analyses(
    patient_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> PaginatedAnalysesResponse:
    store = _get_store(request)
    patient = store.get_patient(current_user.user_id, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' was not found.",
        )
    linked = [
        j for j in store.list_jobs(current_user.user_id) if j.patient_id == patient.patient_id
    ]
    return PaginatedAnalysesResponse(
        items=linked[offset : offset + limit],
        total=len(linked),
        limit=limit,
        offset=offset,
    )


# ---------------------------------------------------------------------------
# Analyses & History & Protected Artifacts
# ---------------------------------------------------------------------------


@router.get("/analyses", response_model=PaginatedAnalysesResponse, tags=["Analyses"])
def list_analyses(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    q: str | None = Query(default=None),
    mode: AnalysisMode | None = Query(default=None),
    model_id: str | None = Query(default=None),
    xai_technique: XAITechnique | None = Query(default=None),
    predicted_class: Literal["PNEUMONIA", "NORMAL", "BLOCKED"] | None = Query(default=None),
    linkage: Literal["linked", "standalone"] | None = Query(default=None),
    job_status: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> PaginatedAnalysesResponse:
    return _filter_and_paginate_jobs(
        _get_store(request).list_jobs(current_user.user_id),
        q=q,
        mode=mode,
        model_id=model_id,
        xai_technique=xai_technique,
        predicted_class=predicted_class,
        linkage=linkage,
        job_status=job_status,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/analyses",
    response_model=AnalysisJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Analyses"],
)
def submit_analysis(
    payload: AnalysisSubmitRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> AnalysisJobResponse:
    store = _get_store(request)
    pipeline = _get_pipeline(request)
    worker = _get_worker(request)

    upload = store.get_upload(current_user.user_id, payload.upload_id)
    if upload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{payload.upload_id}' was not found.",
        )

    if upload.review_status not in ("auto_accepted", "approved") or upload.reviewed_sha256 != upload.sha256:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This image has not passed chest X-ray validation for its exact file digest.",
        )
    if upload.review_status == "auto_accepted":
        expected_method = getattr(pipeline, "AUTO_VALIDATION_METHOD", "cxr_auto_validation_v1")
        expected_policy = getattr(pipeline, "AUTO_VALIDATION_POLICY_VERSION", "2026-12-08.v1")
        if (
            upload.validation_source != "auto_policy"
            or upload.validation_method != expected_method
            or upload.validation_policy_version != expected_policy
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This image's automatic validation record is incomplete or outdated. Please re-upload the image.",
            )

    normalized_patient_id: str | None = None
    if payload.patient_id is not None:
        patient = store.get_patient(current_user.user_id, payload.patient_id)
        if patient is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Linked patient '{payload.patient_id}' was not found.",
            )
        if patient.status != "Active":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Linked patient '{patient.patient_id}' is '{patient.status}'; only Active patients can receive new analyses.",
            )
        normalized_patient_id = patient.patient_id

    try:
        if payload.mode == AnalysisMode.DEEP:
            engine_req = AnalysisRequest(
                mode=AnalysisMode.DEEP,
                model_ids=[ModelId.RESNET18, ModelId.DENSENET121, ModelId.VGG16, ModelId.DAVIT_TINY],
                primary_model_id=ModelId.DAVIT_TINY,
                explanations=[
                    XAITechnique.GRADCAM,
                    XAITechnique.GRADCAM_PLUS,
                    XAITechnique.LIME,
                    XAITechnique.SHAP,
                ],
                run_segmentation=True,
                use_lung_focused_input=payload.use_lung_focused_input,
                target_class_index=payload.target_class_index,
                save_artifacts=True,
                compute_attribution_proxy=True,
                attribution_proxy_threshold=payload.attribution_proxy_threshold,
                lime_num_samples=payload.lime_num_samples,
                lime_batch_size=payload.lime_batch_size,
                shap_max_evals=payload.shap_max_evals,
                shap_batch_size=payload.shap_batch_size,
            )
        else:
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
        budget_cfg = (
            replace(pipeline.config, max_explanation_combinations=16)
            if engine_req.mode == AnalysisMode.DEEP
            else pipeline.config
        )
        validate_request_budget(
            engine_req,
            budget_cfg,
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
        patient_id=normalized_patient_id,
        job_status="queued",
        progress_pct=5,
        progress_stage="Preparing your X-ray",
        models_completed=0,
        models_total=len(requested_models),
        explanations_completed=0,
        explanations_total=len(requested_models) * len(engine_req.explanations),
        request_config=engine_req.model_dump(mode="json"),
    )

    try:
        worker.submit(
            QueuedInferenceTask(
                analysis_id=analysis_id,
                user_id=current_user.user_id,
                upload_id=upload.upload_id,
                request=engine_req,
            ),
            on_accept=lambda: store.create_job(current_user.user_id, job),
        )
    except QueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc

    return job


@router.get("/analyses/{analysis_id}", response_model=AnalysisJobResponse, tags=["Analyses"])
def get_analysis(
    analysis_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> AnalysisJobResponse:
    job = _get_store(request).get_job(current_user.user_id, analysis_id)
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
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> ArtifactManifestResponse:
    store = _get_store(request)
    if store.get_job(current_user.user_id, analysis_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis job '{analysis_id}' was not found.",
        )
    records = store.get_artifacts(current_user.user_id, analysis_id)
    return ArtifactManifestResponse(
        analysis_id=analysis_id,
        artifacts=[r.item for r in records],
    )


@router.get("/analyses/{analysis_id}/artifacts/{artifact_id}", tags=["Artifacts"])
def get_analysis_artifact(
    analysis_id: str,
    artifact_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> StreamingResponse:
    store = _get_store(request)
    storage = _get_storage(request)
    if store.get_job(current_user.user_id, analysis_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis job '{analysis_id}' was not found.",
        )
    record = store.get_artifact(current_user.user_id, analysis_id, artifact_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact_id}' was not found for analysis '{analysis_id}'.",
        )
    try:
        stream = storage.iter_stream(str(record.file_path))
    except ObjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact_id}' is unavailable in private storage.",
        ) from exc
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error_message(exc, "artifact_stream"),
        ) from exc

    return StreamingResponse(
        stream,
        media_type=record.item.media_type,
        headers={"Cache-Control": "no-store, private", "Pragma": "no-cache"},
    )


# ---------------------------------------------------------------------------
# PDF Reports (Materialize Temp Artifacts -> ReportLab -> Upload to R2 -> Cleanup)
# ---------------------------------------------------------------------------


def _generate_and_store_pdf(
    *,
    user_id: str,
    report_id: str,
    store: StateRepository,
    storage: ObjectStorage,
    quota: StorageQuotaManager,
    settings: ApiSettings,
    job: AnalysisJobResponse,
    existing: StoredReportRecord | None = None,
) -> StoredReportRecord:
    existing_is_ready = existing is not None and existing.report.status == "ready"
    previous_file_path = str(existing.file_path) if existing is not None else None
    report_key = build_report_key(
        user_id,
        report_id,
        version=uuid.uuid4().hex[:8] if existing_is_ready else None,
    )
    uploaded_new_object = False
    now = datetime.now(timezone.utc).isoformat()
    patient = store.get_patient(user_id, job.patient_id) if job.patient_id else None
    stored_artifacts = store.get_artifacts(user_id, job.analysis_id)

    record_meta = (
        existing.report
        if existing
        else ReportRecord(
            report_id=report_id,
            analysis_id=job.analysis_id,
            patient_id=job.patient_id,
            status="ready",
            created_at=now,
            updated_at=now,
            pdf_url=f"{settings.api_prefix}/reports/{report_id}/pdf",
        )
    )

    preferred_kinds = {
        "normalized_image",
        "segmentation_overlay",
        "xai_overlay",
        "xai_heatmap",
        "xai_positive_overlay",
        "xai_negative_overlay",
        "segmentation_combined_mask",
    }

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_tmp_path = Path(tmp_dir) / f"{report_id}.pdf"
            temp_artifacts: list[StoredArtifactRecord] = []

            with ExitStack() as stack:
                for art in stored_artifacts:
                    if art.item.kind not in preferred_kinds or len(temp_artifacts) >= 6:
                        continue
                    try:
                        local_png = stack.enter_context(
                            storage.materialize_temp_file(str(art.file_path), suffix=".png")
                        )
                        temp_artifacts.append(
                            StoredArtifactRecord(
                                item=art.item,
                                file_path=local_png,
                                storage_provider=art.storage_provider,
                                size_bytes=art.size_bytes,
                            )
                        )
                    except ObjectStorageError:
                        # Skip unavailable optional visual without crashing report generation
                        continue

                generate_analysis_pdf_report(
                    output_path=pdf_tmp_path,
                    report=record_meta,
                    job=job,
                    patient=patient,
                    artifacts=temp_artifacts,
                )

            pdf_size = pdf_tmp_path.stat().st_size
            with quota.reserve(store, user_id, pdf_size):
                uploaded_size = storage.put_file(
                    report_key, pdf_tmp_path, content_type="application/pdf"
                )
                uploaded_new_object = True
                try:
                    if existing is not None:
                        updated = store.update_report(
                            user_id,
                            report_id,
                            status="ready",
                            error=None,
                            file_path=Path(report_key),
                            size_bytes=uploaded_size,
                        )
                        assert updated is not None
                        stored = updated
                    else:
                        stored = StoredReportRecord(
                            report=record_meta,
                            file_path=Path(report_key),
                            user_id=user_id,
                            storage_provider=storage.provider_name,
                            size_bytes=uploaded_size,
                        )
                        store.save_report(user_id, stored)
                except Exception:
                    safe_delete_object_or_enqueue(
                        store,
                        storage,
                        report_key,
                        reason="report_metadata_rollback",
                    )
                    raise

        if existing_is_ready and previous_file_path and previous_file_path != report_key:
            safe_delete_object_or_enqueue(
                store,
                storage,
                previous_file_path,
                reason="report_regeneration_cleanup",
            )

        try:
            if store.get_settings(user_id).notify_report_ready:
                store.add_notification(
                    user_id,
                    kind="report",
                    title=f"Report Ready — {report_id}",
                    message=f"Downloadable A4 research PDF generated for {job.analysis_id}.",
                    related_id=report_id,
                    link_to=f"/reports/{report_id}/preview",
                )
            store.add_activity(
                user_id,
                event=f"Generated A4 PDF report ({report_id})",
                context=job.analysis_id,
                status="Completed",
            )
        except Exception:
            # Post-commit notification/activity logging must never roll back or fail a committed PDF.
            pass
        return stored
    except StorageQuotaExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        if uploaded_new_object:
            safe_delete_object_or_enqueue(
                store,
                storage,
                report_key,
                reason="report_failure_cleanup",
            )
        err = sanitize_error_message(exc, "pdf_generation")
        if existing_is_ready:
            # Never clobber or lose a previously valid report on failed regeneration
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Report regeneration failed; previous valid report preserved: {err}",
            ) from exc
        if existing is not None:
            store.update_report(user_id, report_id, status="failed", error=err, file_path=Path(report_key))
        else:
            record_meta.status = "failed"
            record_meta.error = err
            store.save_report(
                user_id,
                StoredReportRecord(
                    report=record_meta,
                    file_path=Path(report_key),
                    user_id=user_id,
                    storage_provider=storage.provider_name,
                    size_bytes=0,
                ),
            )
        store.add_activity(
            user_id,
            event=f"PDF generation failed ({report_id})",
            context=job.analysis_id,
            status="Failed",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate PDF report: {err}",
        ) from exc


@router.get("/reports", response_model=PaginatedReportsResponse, tags=["Reports"])
def list_reports(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> PaginatedReportsResponse:
    records = _get_store(request).list_reports(current_user.user_id)
    items = [r.report for r in records]
    return PaginatedReportsResponse(
        items=items[offset : offset + limit],
        total=len(items),
        limit=limit,
        offset=offset,
    )


@router.post(
    "/reports",
    response_model=ReportRecord,
    status_code=status.HTTP_201_CREATED,
    tags=["Reports"],
)
def create_report(
    payload: ReportCreateRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> ReportRecord:
    store = _get_store(request)
    storage = _get_storage(request)
    quota = _get_quota(request)

    job = store.get_job(current_user.user_id, payload.analysis_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{payload.analysis_id}' was not found.",
        )
    if job.job_status in ("queued", "running"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Analysis '{payload.analysis_id}' is still '{job.job_status}'; wait for completion before generating a report.",
        )

    if not payload.force_regenerate:
        existing_ready = store.find_ready_report_for_analysis(current_user.user_id, payload.analysis_id)
        if existing_ready is not None and storage.exists(str(existing_ready.file_path)):
            return existing_ready.report

    report_id = f"rpt_{uuid.uuid4().hex[:12]}"
    stored = _generate_and_store_pdf(
        user_id=current_user.user_id,
        report_id=report_id,
        store=store,
        storage=storage,
        quota=quota,
        settings=settings,
        job=job,
    )
    return stored.report


@router.get("/reports/{report_id}", response_model=ReportRecord, tags=["Reports"])
def get_report(
    report_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> ReportRecord:
    rec = _get_store(request).get_report(current_user.user_id, report_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' was not found.",
        )
    return rec.report


@router.get("/reports/{report_id}/pdf", tags=["Reports"])
def download_report_pdf(
    report_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> StreamingResponse:
    rec = _get_store(request).get_report(current_user.user_id, report_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' was not found.",
        )
    if rec.report.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Report '{report_id}' is not ready (status={rec.report.status}).",
        )
    storage = _get_storage(request)
    try:
        stream = storage.iter_stream(str(rec.file_path))
    except ObjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF object for report '{report_id}' is unavailable in private storage.",
        ) from exc
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error_message(exc, "report_stream"),
        ) from exc

    return StreamingResponse(
        stream,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{report_id}.pdf"',
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
        },
    )


@router.post("/reports/{report_id}/retry", response_model=ReportRecord, tags=["Reports"])
def retry_report(
    report_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> ReportRecord:
    store = _get_store(request)
    storage = _get_storage(request)
    quota = _get_quota(request)

    rec = store.get_report(current_user.user_id, report_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' was not found.",
        )
    job = store.get_job(current_user.user_id, rec.report.analysis_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Parent analysis '{rec.report.analysis_id}' was not found.",
        )
    stored = _generate_and_store_pdf(
        user_id=current_user.user_id,
        report_id=report_id,
        store=store,
        storage=storage,
        quota=quota,
        settings=settings,
        job=job,
        existing=rec,
    )
    return stored.report


@router.delete(
    "/reports/{report_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Reports"],
)
def delete_report(
    report_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Response:
    store = _get_store(request)
    storage = _get_storage(request)
    removed = store.delete_report(current_user.user_id, report_id)
    if removed is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' was not found.",
        )
    try:
        if removed.report.status == "ready":
            storage.delete_object(str(removed.file_path))
    except ObjectStorageError as exc:
        safe_delete_object_or_enqueue(
            store,
            storage,
            str(removed.file_path),
            reason="report_delete",
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Report metadata deleted, but object removal failed: {sanitize_error_message(exc, 'report_delete')}",
        ) from exc

    store.add_activity(
        current_user.user_id,
        event=f"Deleted report ({report_id})",
        context=removed.report.analysis_id,
        status="Completed",
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Dashboard & Analytics (User-Isolated)
# ---------------------------------------------------------------------------


@router.get("/dashboard", response_model=DashboardResponse, tags=["Analytics"])
def get_dashboard(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> DashboardResponse:
    return compute_dashboard_summary(_get_store(request), current_user.user_id)


@router.get("/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
def get_analytics(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
) -> AnalyticsResponse:
    return compute_analytics_summary(
        _get_store(request),
        current_user.user_id,
        date_from=date_from,
        date_to=date_to,
        model_id=model_id,
    )


# ---------------------------------------------------------------------------
# Notifications, Settings, Activity, Storage & Bounded Export
# ---------------------------------------------------------------------------


@router.get("/notifications", response_model=NotificationListResponse, tags=["Workspace"])
def list_notifications(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> NotificationListResponse:
    items = _get_store(request).list_notifications(current_user.user_id)
    unread = sum(1 for n in items if not n.read)
    return NotificationListResponse(
        items=items[offset : offset + limit],
        total=len(items),
        unread_count=unread,
        limit=limit,
        offset=offset,
    )


@router.patch(
    "/notifications/{notification_id}",
    response_model=NotificationRecord,
    tags=["Workspace"],
)
def update_notification(
    notification_id: str,
    payload: NotificationUpdateRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> NotificationRecord:
    updated = _get_store(request).set_notification_read(
        current_user.user_id, notification_id, payload.read
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Notification '{notification_id}' was not found.",
        )
    return updated


@router.post("/notifications/read-all", tags=["Workspace"])
def mark_all_notifications_read(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> dict[str, int]:
    marked = _get_store(request).mark_all_notifications_read(current_user.user_id)
    return {"marked_read": marked}


@router.get("/settings", response_model=SettingsState, tags=["Workspace"])
def get_settings(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> SettingsState:
    return _get_store(request).get_settings(current_user.user_id)


@router.patch("/settings", response_model=SettingsState, tags=["Workspace"])
def update_settings(
    payload: SettingsUpdateRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
) -> SettingsState:
    store = _get_store(request)
    pipeline = _get_pipeline(request)
    if payload.preferred_model and payload.preferred_model.value not in pipeline.registry.supported_models:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported preferred_model '{payload.preferred_model.value}'.",
        )
    try:
        return store.update_settings(current_user.user_id, payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=sanitize_error_message(exc, "settings_update"),
        ) from exc


@router.get("/activity", response_model=PaginatedActivityResponse, tags=["Workspace"])
def list_activity(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> PaginatedActivityResponse:
    events = _get_store(request).list_activity(current_user.user_id)
    return PaginatedActivityResponse(
        items=events[offset : offset + limit],
        total=len(events),
        limit=limit,
        offset=offset,
    )


@router.get("/storage/usage", response_model=StorageUsageResponse, tags=["Workspace"])
def get_storage_usage(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> StorageUsageResponse:
    store = _get_store(request)
    storage = _get_storage(request)
    try:
        drain_pending_object_deletions(store, storage, limit=5)
    except Exception:
        pass
    return compute_storage_usage(
        store,
        current_user.user_id,
        settings,
        storage.provider_name,
    )


@router.get("/export", tags=["Workspace"])
def export_research_bundle(
    request: Request,
    current_user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> StreamingResponse:
    store = _get_store(request)
    storage = _get_storage(request)
    try:
        spool = build_research_export_spool(
            store=store,
            storage=storage,
            user_id=current_user.user_id,
            settings=settings,
        )
    except StorageQuotaExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error_message(exc, "export_storage"),
        ) from exc

    store.add_activity(
        current_user.user_id,
        event="Exported research workspace bundle",
        context="radilens_research_export.zip",
        status="Completed",
    )

    def _stream_and_close():
        try:
            while chunk := spool.read(65536):
                yield chunk
        finally:
            spool.close()

    return StreamingResponse(
        _stream_and_close(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="radilens_research_export.zip"',
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
        },
    )
