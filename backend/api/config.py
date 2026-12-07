"""API configuration, Supabase verification settings, and local dev options."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from backend.config import PROJECT_ROOT


def load_private_env() -> None:
    """Load private .env variables without overriding existing shell/ML environment variables."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)


load_private_env()


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return (
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        )
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ApiSettings:
    """Server-side configuration for the RadiLens FastAPI wrapper."""

    host: str = field(default_factory=lambda: os.getenv("RADILENS_API_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("RADILENS_API_PORT", "8000")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _parse_origins(os.getenv("RADILENS_CORS_ORIGINS"))
    )

    # Authentication & database
    auth_mode: Literal["supabase", "local_dev"] = field(
        default_factory=lambda: os.getenv("RADILENS_AUTH_MODE", "supabase").strip().lower()  # type: ignore[arg-type]
    )
    enable_local_operator_mode: bool = field(
        default_factory=lambda: _env_bool("RADILENS_ENABLE_LOCAL_OPERATOR_MODE", False)
    )
    operator_token: str | None = field(
        default_factory=lambda: os.getenv("RADILENS_OPERATOR_TOKEN") or None
    )
    supabase_url: str | None = field(
        default_factory=lambda: (os.getenv("SUPABASE_URL") or "").rstrip("/") or None
    )
    supabase_jwt_issuer: str | None = field(
        default_factory=lambda: (os.getenv("SUPABASE_JWT_ISSUER") or "").rstrip("/") or None
    )
    supabase_jwt_audience: str = field(
        default_factory=lambda: os.getenv("SUPABASE_JWT_AUDIENCE", "authenticated")
    )
    supabase_jwks_url: str | None = field(
        default_factory=lambda: os.getenv("SUPABASE_JWKS_URL") or None
    )
    supabase_jwt_secret: str | None = field(
        default_factory=lambda: os.getenv("SUPABASE_JWT_SECRET") or None
    )
    database_url: str | None = field(
        default_factory=lambda: os.getenv("DATABASE_URL") or None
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
    service_version: str = "4.1.0"

    def __post_init__(self) -> None:
        if self.auth_mode not in ("supabase", "local_dev"):
            raise ValueError(
                f"Unsupported RADILENS_AUTH_MODE='{self.auth_mode}'. Allowed values: 'supabase', 'local_dev'."
            )

    @property
    def effective_issuer(self) -> str | None:
        if self.supabase_jwt_issuer:
            return self.supabase_jwt_issuer
        if self.supabase_url:
            return f"{self.supabase_url}/auth/v1"
        return None

    @property
    def effective_jwks_url(self) -> str | None:
        if self.supabase_jwks_url:
            return self.supabase_jwks_url
        if self.supabase_url:
            return f"{self.supabase_url}/auth/v1/.well-known/jwks.json"
        return None
