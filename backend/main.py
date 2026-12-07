"""FastAPI application entry point for RadiLens V2 Core AI Backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from backend.api.config import ApiSettings
from backend.api.routes import router as api_v1_router
from backend.api.schemas import ApiErrorResponse
from backend.api.storage import InMemoryStateStore
from backend.api.worker import InferenceWorker
from backend.config import EngineConfig, get_default_config
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.security import sanitize_error_message


def create_app(
    *,
    pipeline: Any | None = None,
    api_settings: ApiSettings | None = None,
    engine_config: EngineConfig | None = None,
) -> FastAPI:
    """Create and configure the RadiLens FastAPI application."""
    settings = api_settings or ApiSettings()
    cfg = engine_config or get_default_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_pipeline = pipeline if pipeline is not None else RadiLensPipeline(config=cfg)
        store = InMemoryStateStore()
        worker = InferenceWorker(pipeline=active_pipeline, store=store, settings=settings)
        app.state.api_settings = settings
        app.state.pipeline = active_pipeline
        app.state.store = store
        app.state.worker = worker
        try:
            yield
        finally:
            worker.shutdown(wait=True)

    app = FastAPI(
        title=settings.service_name,
        version=settings.service_version,
        description=(
            "Local research REST API exposing the RadiLens V2 chest radiograph inference "
            "and explainability pipeline."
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
