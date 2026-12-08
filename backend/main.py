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
from backend.api.remote_inference import RemoteHTTPPipeline, RemoteHuggingFacePipeline
from backend.api.routes import router as api_v1_router
from backend.api.schemas import ApiErrorResponse
from backend.api.security import InMemoryRateLimiter
from backend.api.storage import InMemoryStateStore, StateRepository
from backend.api.worker import InferenceWorker
from backend.config import EngineConfig, get_default_config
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


def _build_pipeline(settings: ApiSettings, cfg: EngineConfig) -> Any:
    if settings.inference_mode == "remote_http":
        logger.info(
            "Initializing remote HTTP inference adapter for '%s'.",
            settings.inference_url,
        )
        return RemoteHTTPPipeline(
            base_url=settings.inference_url or "",
            token=settings.inference_token or "",
            config=cfg,
            review_signing_secret=settings.review_signing_secret,
            timeout_seconds=settings.inference_timeout_seconds,
        )
    if settings.inference_mode == "remote_hf":
        logger.info(
            "Initializing remote Hugging Face inference adapter for Space '%s'.",
            settings.hf_space_id,
        )
        return RemoteHuggingFacePipeline(
            space_id=settings.hf_space_id,
            hf_token=settings.hf_token,
            config=cfg,
            review_signing_secret=settings.review_signing_secret,
            timeout_seconds=settings.hf_timeout_seconds,
        )
    from backend.ml.pipeline import RadiLensPipeline

    return RadiLensPipeline(config=cfg)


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
        active_pipeline = pipeline if pipeline is not None else _build_pipeline(settings, cfg)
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
            "RadiLens chest radiograph inference, explainability, private R2 storage, "
            "and user-isolated workspace REST API."
        ),
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
        openapi_url=None if settings.is_production else "/openapi.json",
        lifespan=lifespan,
    )

    rate_limiter = InMemoryRateLimiter(window_seconds=60.0, max_keys=4096)
    app.state.rate_limiter = rate_limiter

    @app.middleware("http")
    async def _security_headers_and_rate_limit(request: Request, call_next):
        path = request.url.path
        if settings.enable_rate_limit and not path.endswith("/health"):
            auth_hdr = request.headers.get("authorization") or ""
            if not auth_hdr.lower().startswith("bearer "):
                client_ip = (
                    request.headers.get("cf-connecting-ip")
                    or (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
                    or (request.client.host if request.client else "unknown")
                )
                allowed, retry_after = rate_limiter.check_and_record(
                    f"ip:{client_ip}", settings.rate_limit_anon_per_min
                )
                if not allowed:
                    return JSONResponse(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        content=ApiErrorResponse(
                            error="Too Many Requests",
                            detail="Rate limit exceeded. Please wait before retrying.",
                            code="http_429",
                        ).model_dump(),
                        headers={"Retry-After": str(retry_after)},
                    )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if path.startswith(settings.api_prefix) and not any(
            path.endswith(pub) for pub in ("/health", "/models", "/capabilities")
        ):
            response.headers.setdefault("Cache-Control", "no-store, private")
            response.headers.setdefault("Pragma", "no-cache")
        if settings.is_production or request.headers.get("x-forwarded-proto") == "https":
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response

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
