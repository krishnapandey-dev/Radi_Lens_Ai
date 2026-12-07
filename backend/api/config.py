"""API configuration and local operator credential settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from backend.config import PROJECT_ROOT


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return (
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        )
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class ApiSettings:
    """Server-side configuration for the RadiLens FastAPI wrapper."""

    host: str = field(default_factory=lambda: os.getenv("RADILENS_API_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("RADILENS_API_PORT", "8000")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _parse_origins(os.getenv("RADILENS_CORS_ORIGINS"))
    )
    operator_token: str | None = field(
        default_factory=lambda: os.getenv("RADILENS_OPERATOR_TOKEN") or None
    )
    uploads_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("RADILENS_UPLOADS_DIR", str(PROJECT_ROOT / "outputs" / "private_uploads"))
        )
    )
    reports_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("RADILENS_REPORTS_DIR", str(PROJECT_ROOT / "outputs" / "private_reports"))
        )
    )
    max_queued_jobs: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_QUEUED_JOBS", "4"))
    )
    api_prefix: str = "/api/v1"
    service_name: str = "RadiLens Core AI API"
    service_version: str = "3.1.0"
