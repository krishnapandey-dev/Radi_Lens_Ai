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
    environment: Literal["development", "production"] = field(
        default_factory=lambda: os.getenv("RADILENS_ENV", "development").strip().lower()  # type: ignore[arg-type]
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _parse_origins(os.getenv("RADILENS_CORS_ORIGINS"))
    )
    enable_rate_limit: bool = field(
        default_factory=lambda: _env_bool("RADILENS_ENABLE_RATE_LIMIT", True)
    )
    rate_limit_auth_per_min: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_RATE_LIMIT_AUTH_PER_MIN", "120"))
    )
    rate_limit_anon_per_min: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_RATE_LIMIT_ANON_PER_MIN", "60"))
    )
    enable_operator_review_routes: bool = field(
        default_factory=lambda: _env_bool(
            "RADILENS_ENABLE_OPERATOR_REVIEW_ROUTES",
            os.getenv("RADILENS_ENV", "development").strip().lower() != "production",
        )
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

    # Private object storage (Cloudflare R2 persistent provider, or explicit local dev/test)
    storage_provider: Literal["r2", "local"] = field(
        default_factory=lambda: os.getenv("RADILENS_STORAGE_PROVIDER", "r2").strip().lower()  # type: ignore[arg-type]
    )
    r2_account_id: str | None = field(
        default_factory=lambda: os.getenv("R2_ACCOUNT_ID") or None
    )
    r2_access_key_id: str | None = field(
        default_factory=lambda: os.getenv("R2_ACCESS_KEY_ID") or None
    )
    r2_secret_access_key: str | None = field(
        default_factory=lambda: os.getenv("R2_SECRET_ACCESS_KEY") or None
    )
    r2_bucket_name: str = field(
        default_factory=lambda: os.getenv("R2_BUCKET_NAME", "radilens-private").strip() or "radilens-private"
    )
    r2_endpoint_url: str | None = field(
        default_factory=lambda: (os.getenv("R2_ENDPOINT_URL") or "").rstrip("/") or None
    )

    # Conservative storage quotas targeting R2 free tier (10 GB allowance -> 8 GB app ceiling)
    global_storage_budget_bytes: int = field(
        default_factory=lambda: int(
            os.getenv("RADILENS_GLOBAL_STORAGE_BUDGET_BYTES", str(8 * 1024 * 1024 * 1024))
        )
    )
    per_user_storage_budget_bytes: int = field(
        default_factory=lambda: int(
            os.getenv("RADILENS_PER_USER_STORAGE_BUDGET_BYTES", str(250 * 1024 * 1024))
        )
    )
    max_export_bytes: int = field(
        default_factory=lambda: int(os.getenv("RADILENS_MAX_EXPORT_BYTES", str(100 * 1024 * 1024)))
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
    # Inference execution mode: local PyTorch vs remote Hugging Face Space vs remote HTTP (Cloud Run)
    inference_mode: Literal["local", "remote_hf", "remote_http"] = field(
        default_factory=lambda: os.getenv("RADILENS_INFERENCE_MODE", "local").strip().lower()  # type: ignore[arg-type]
    )
    inference_url: str | None = field(
        default_factory=lambda: (os.getenv("RADILENS_INFERENCE_URL") or "").strip().rstrip("/") or None
    )
    inference_token: str | None = field(
        default_factory=lambda: (os.getenv("RADILENS_INFERENCE_TOKEN") or "").strip() or None
    )
    inference_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_INFERENCE_TIMEOUT_SECONDS", "600"))
    )
    hf_space_id: str = field(
        default_factory=lambda: os.getenv("HF_SPACE_ID", "Krishnap07/radilens-inference").strip()
        or "Krishnap07/radilens-inference"
    )
    hf_token: str | None = field(
        default_factory=lambda: (os.getenv("HF_TOKEN") or "").strip() or None
    )
    hf_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("RADILENS_HF_TIMEOUT_SECONDS", "180"))
    )
    review_signing_secret: str | None = field(
        default_factory=lambda: (os.getenv("RADILENS_REVIEW_SIGNING_SECRET") or "").strip() or None
    )

    api_prefix: str = "/api/v1"
    service_name: str = "RadiLens Core AI API"
    service_version: str = "4.1.0"

    def __post_init__(self) -> None:
        if self.environment not in ("development", "production"):
            raise ValueError(
                f"Unsupported RADILENS_ENV='{self.environment}'. Allowed values: 'development', 'production'."
            )
        if self.auth_mode not in ("supabase", "local_dev"):
            raise ValueError(
                f"Unsupported RADILENS_AUTH_MODE='{self.auth_mode}'. Allowed values: 'supabase', 'local_dev'."
            )
        if self.storage_provider not in ("r2", "local"):
            raise ValueError(
                f"Unsupported RADILENS_STORAGE_PROVIDER='{self.storage_provider}'. Allowed values: 'r2', 'local'."
            )
        if self.inference_mode not in ("local", "remote_hf", "remote_http"):
            raise ValueError(
                f"Unsupported RADILENS_INFERENCE_MODE='{self.inference_mode}'. "
                "Allowed values: 'local', 'remote_hf', 'remote_http'."
            )
        if self.inference_mode == "remote_http":
            if not self.inference_url or not self.inference_token:
                raise ValueError(
                    "RADILENS_INFERENCE_URL and RADILENS_INFERENCE_TOKEN are required when "
                    "RADILENS_INFERENCE_MODE='remote_http'."
                )
            if self.environment == "production" and not self.inference_url.startswith("https://"):
                raise ValueError(
                    "RADILENS_INFERENCE_URL must use https:// in production."
                )
        if self.environment == "production":
            if self.auth_mode == "local_dev" or self.enable_local_operator_mode:
                raise ValueError(
                    "Local operator authentication must be disabled in production (RADILENS_ENV=production)."
                )
            if "*" in self.cors_origins:
                raise ValueError(
                    "Wildcard CORS origin '*' is prohibited in production (RADILENS_ENV=production)."
                )
            if self.inference_mode == "remote_hf" and not self.hf_token:
                raise ValueError(
                    "HF_TOKEN is required when RADILENS_INFERENCE_MODE='remote_hf' in production."
                )

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def effective_r2_endpoint(self) -> str | None:
        if self.r2_endpoint_url:
            return self.r2_endpoint_url
        if self.r2_account_id:
            return f"https://{self.r2_account_id}.r2.cloudflarestorage.com"
        return None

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
