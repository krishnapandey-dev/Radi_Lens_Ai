"""Supabase JWT authentication, reviewer permission enforcement, and path-containment helpers."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import secrets
from pathlib import Path
from threading import Lock
import time
from typing import Any, Literal

from fastapi import Depends, Header, HTTPException, Request, status
import jwt
from jwt import PyJWKClient

from backend.api.config import ApiSettings


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified caller identity derived exclusively from server-verified credentials."""

    user_id: str
    email: str
    auth_source: Literal["supabase_jwt", "local_operator"]
    is_reviewer: bool = False


def get_api_settings(request: Request) -> ApiSettings:
    return request.app.state.api_settings


def _extract_bearer(
    authorization: str | None,
    x_radilens_operator_token: str | None,
) -> tuple[str | None, bool]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip(), False
    if x_radilens_operator_token:
        return x_radilens_operator_token.strip(), True
    return None, False


def verify_supabase_jwt(
    token: str,
    settings: ApiSettings,
    *,
    jwks_client: PyJWKClient | None = None,
) -> dict[str, Any]:
    """Cryptographically verify Supabase access JWT signature, issuer, audience, and expiry."""
    issuer = settings.effective_issuer
    if not issuer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase JWT issuer is not configured on the server.",
        )

    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    alg = str(header.get("alg", "")).upper()
    if not alg or alg == "NONE":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unsupported token signing algorithm.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    signing_key: Any = None
    allowed_algs: list[str] = []
    if alg == "HS256":
        if not settings.supabase_jwt_secret:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="HS256 verification key is not configured.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        signing_key = settings.supabase_jwt_secret
        allowed_algs = ["HS256"]
    elif alg in {"ES256", "RS256"}:
        jwks_url = settings.effective_jwks_url
        if not jwks_url and jwks_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Supabase JWKS URL is not configured on the server.",
            )
        active_client = jwks_client or PyJWKClient(jwks_url or "")
        try:
            signing_key = active_client.get_signing_key_from_jwt(token).key
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unable to resolve token signing key.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        allowed_algs = [alg]
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Unsupported token algorithm '{alg}'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        claims = jwt.decode(
            token,
            key=signing_key,
            algorithms=allowed_algs,
            audience=settings.supabase_jwt_audience,
            issuer=issuer,
            options={
                "verify_signature": True,
                "verify_exp": True,
                "verify_iss": True,
                "verify_aud": True,
                "require": ["sub", "exp", "iss", "aud"],
            },
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    sub = str(claims.get("sub") or "").strip()
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token missing subject claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return claims


def require_authenticated_user(
    request: Request,
    settings: ApiSettings = Depends(get_api_settings),
    authorization: str | None = Header(default=None),
    x_radilens_operator_token: str | None = Header(default=None),
) -> AuthenticatedUser:
    """Authenticate caller via verified Supabase JWT or explicitly enabled local dev operator token."""
    presented, from_operator_header = _extract_bearer(authorization, x_radilens_operator_token)
    store = request.app.state.store

    if not presented:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credential is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Local operator token is ONLY honored when BOTH auth_mode='local_dev' AND enable_local_operator_mode=True
    if (
        settings.auth_mode == "local_dev"
        and settings.enable_local_operator_mode
        and settings.operator_token
        and secrets.compare_digest(presented, settings.operator_token)
    ):
        user_id = "local-operator"
        store.ensure_user_profile(user_id=user_id, email="operator@radilens.local")
        return AuthenticatedUser(
            user_id=user_id,
            email="operator@radilens.local",
            auth_source="local_operator",
            is_reviewer=True,
        )

    if from_operator_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Operator header rejected when local operator mode is disabled or token mismatches.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    jwks_client = getattr(request.app.state, "jwks_client", None)
    claims = verify_supabase_jwt(presented, settings, jwks_client=jwks_client)
    user_id = str(claims["sub"]).strip()
    email = str(claims.get("email") or f"{user_id}@users.radilens.local")

    store.ensure_user_profile(user_id=user_id, email=email)
    rate_limiter = getattr(request.app.state, "rate_limiter", None)
    if settings.enable_rate_limit and rate_limiter is not None:
        allowed, retry_after = rate_limiter.check_and_record(
            f"user:{user_id}", settings.rate_limit_auth_per_min
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before retrying.",
                headers={"Retry-After": str(retry_after)},
            )

    is_reviewer = store.is_authorized_reviewer(user_id)
    return AuthenticatedUser(
        user_id=user_id,
        email=email,
        auth_source="supabase_jwt",
        is_reviewer=is_reviewer,
    )


def require_trusted_reviewer(
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: ApiSettings = Depends(get_api_settings),
) -> AuthenticatedUser:
    """Enforce server-assigned reviewer permission separately from ordinary researcher access."""
    if settings.is_production and not settings.enable_operator_review_routes:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-user operator review endpoints are disabled in production.",
        )
    if not user.is_reviewer:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Trusted reviewer authorization is required for image review decisions.",
        )
    return user


class InMemoryRateLimiter:
    """Thread-safe bounded sliding-window per-key rate limiter (60-second window)."""

    def __init__(self, window_seconds: float = 60.0, max_keys: int = 4096) -> None:
        self._window = window_seconds
        self._max_keys = max(1, max_keys)
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()

    def check_and_record(self, key: str, limit: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            q = self._hits.get(key)
            if q is None:
                if len(self._hits) >= self._max_keys:
                    # Evict oldest/idle keys to bound memory strictly
                    stale = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
                    for k in stale[: max(1, len(stale))]:
                        self._hits.pop(k, None)
                    while len(self._hits) >= self._max_keys:
                        self._hits.popitem(last=False)
                q = deque()
                self._hits[key] = q
            else:
                self._hits.move_to_end(key)

            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self._window - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


# Backwards-compatible alias for legacy tests/imports
require_operator_access = require_authenticated_user


def is_path_within(candidate: Path, root: Path) -> bool:
    """Verify strict directory containment after symlink resolution."""
    try:
        resolved_candidate = candidate.resolve()
        resolved_root = root.resolve()
        return resolved_candidate.is_relative_to(resolved_root)
    except OSError:
        return False
