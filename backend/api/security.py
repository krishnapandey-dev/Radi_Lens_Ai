"""Protected access dependencies and path-containment helpers for the API layer."""

from __future__ import annotations

import secrets
from pathlib import Path

from fastapi import Depends, Header, HTTPException, Request, status

from backend.api.config import ApiSettings


def get_api_settings(request: Request) -> ApiSettings:
    return request.app.state.api_settings


def require_operator_access(
    settings: ApiSettings = Depends(get_api_settings),
    authorization: str | None = Header(default=None),
    x_radilens_operator_token: str | None = Header(default=None),
) -> str:
    """Enforce server-configured local operator credential on protected endpoints."""
    configured = settings.operator_token
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server operator credential is not configured (set RADILENS_OPERATOR_TOKEN).",
        )

    presented: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        presented = authorization[7:].strip()
    elif x_radilens_operator_token:
        presented = x_radilens_operator_token.strip()

    if not presented or not secrets.compare_digest(presented, configured):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid operator credential.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return "local-operator"


def is_path_within(candidate: Path, root: Path) -> bool:
    """Verify strict directory containment after symlink resolution."""
    try:
        resolved_candidate = candidate.resolve()
        resolved_root = root.resolve()
        return resolved_candidate.is_relative_to(resolved_root)
    except OSError:
        return False
