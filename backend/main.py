"""FastAPI application entry point for RadiLens V2 Core AI Backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from jwt import PyJWKClient
import uvicorn

from backend.api.config import ApiSettings, load_private_env
from backend.api.object_storage import (
    LocalObjectStorage,
    ObjectStorage,
    R2ObjectStorage,
    StorageQuotaManager,
    drain_pending_object_deletions,
)
from backend.api.postgres_store import PostgresStateStore
from backend.api.routes import router as api_v1_router
from backend.api.schemas import ApiErrorResponse
from backend.api.storage import InMemoryStateStore, StateRepository
from backend.api.worker import InferenceWorker
from backend.config import EngineConfig, get_default_config
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.security import sanitize_error_message

logger = logging.getLogger("radilens.api.main")


def _build_storage(settings: ApiSettings) -> ObjectStorage:
    if settings.storage_provider == "r2":
        endpoint = settings.effective_r2_endpoint
        if not (settings.r2_access_key_id and settings.r2_secret_access_key and endpoint and settings.r2_bucket_name):
            raise RuntimeError(
                "Cloudflare R2 credentials (R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME, "
                "and R2_ENDPOINT_URL or R2_ACCOUNT_ID) are required when RADILENS_STORAGE_PROVIDER=r2; "
                "refusing to fall back to local storage."
            )
        return R2ObjectStorage(
            bucket_name=settings.r2_bucket_name,
            access_key_id=settings.r2_access_key_id,
            secret_access_key=settings.r2_secret_access_key,
            endpoint_url=endpoint,
        )
    return LocalObjectStorage(settings.uploads_dir.parent / "local_objects")


def create_app(
    *,
    pipeline: Any | None = None,
    store: StateRepository | None = None,
    storage: ObjectStorage | None = None,
    api_settings: ApiSettings | None = None,
    engine_config: EngineConfig | None = None,
) -> FastAPI:
    """Create and configure the RadiLens FastAPI application."""
    load_private_env()
    settings = api_settings or ApiSettings()
    cfg = engine_config or get_default_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if store is None and settings.auth_mode == "supabase" and not settings.database_url:
            raise RuntimeError(
                "DATABASE_URL is required when RADILENS_AUTH_MODE=supabase; "
                "refusing to fall back to in-memory persistence."
            )

        active_storage: ObjectStorage = storage if storage is not None else _build_storage(settings)
        active_pipeline = pipeline if pipeline is not None else RadiLensPipeline(config=cfg)
        if store is not None:
            active_store: StateRepository = store
        elif settings.database_url:
            active_store = PostgresStateStore(
                settings.database_url,
                api_prefix=settings.api_prefix,
            )
        else:
            active_store = InMemoryStateStore()

        reconciled = active_store.reconcile_interrupted_jobs()
        if reconciled:
            logger.warning("Reconciled %d interrupted job(s) to failed on startup.", reconciled)

        try:
            drained = drain_pending_object_deletions(active_store, active_storage, limit=25)
            if drained:
                logger.info("Drained %d pending object deletion(s) on startup.", drained)
        except Exception:
            logger.warning("Failed to drain pending object deletions on startup.", exc_info=True)

        quota = StorageQuotaManager(
            per_user_budget_bytes=settings.per_user_storage_budget_bytes,
            global_budget_bytes=settings.global_storage_budget_bytes,
        )
        worker = InferenceWorker(
            pipeline=active_pipeline,
            store=active_store,
            storage=active_storage,
            quota=quota,
            settings=settings,
        )
        app.state.api_settings = settings
        app.state.pipeline = active_pipeline
        app.state.store = active_store
        app.state.storage = active_storage
        app.state.quota = quota
        app.state.worker = worker
        app.state.jwks_client = (
            PyJWKClient(settings.effective_jwks_url)
            if settings.effective_jwks_url
            else None
        )
        try:
            yield
        finally:
            worker.shutdown(wait=True)
            if store is None:
                active_store.close()

    app = FastAPI(
        title=settings.service_name,
        version=settings.service_version,
        description=(
            "RadiLens V2 chest radiograph inference, explainability, private R2 storage, "
            "and user-isolated research workspace REST API."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-RadiLens-Operator-Token"],
    )

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        detail = sanitize_error_message(str(exc.detail), "http_exception")
        payload = ApiErrorResponse(
            error="HTTP Error",
            detail=detail,
            code=f"http_{exc.status_code}",
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {"msg": "Validation failed", "loc": []}
        loc = ".".join(str(p) for p in first_err.get("loc", []))
        msg = first_err.get("msg", "Invalid request")
        detail = sanitize_error_message(f"{loc}: {msg}" if loc else msg, "request_validation")
        payload = ApiErrorResponse(
            error="Validation Error",
            detail=detail,
            code="validation_error",
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        detail = sanitize_error_message(exc, "unhandled_api_error")
        payload = ApiErrorResponse(
            error="Internal Server Error",
            detail=detail,
            code="internal_error",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    app.include_router(api_v1_router, prefix=settings.api_prefix)
    return app


app = create_app()


if __name__ == "__main__":
    _settings = ApiSettings()
    uvicorn.run(
        "backend.main:app",
        host=_settings.host,
        port=_settings.port,
        reload=False,
    )
