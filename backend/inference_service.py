"""Standalone provider-independent CPU inference service for Google Cloud Run."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from backend.config import EngineConfig, get_default_config
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.security import sanitize_error_message
from backend.ml.validation import validate_and_load_image
from backend.schemas import AnalysisRequest, AnalysisResponse

logger = logging.getLogger("radilens.inference_service")

_PNG_SUFFIXES_SEG = (
    "_combined_mask.png",
    "_left_mask.png",
    "_right_mask.png",
    "_lung_focused.png",
    "_overlay.png",
)


@lru_cache(maxsize=1)
def get_pipeline() -> RadiLensPipeline:
    """Initialize and cache one RadiLensPipeline instance per process."""
    cfg: EngineConfig = get_default_config()
    return RadiLensPipeline(config=cfg)


def _require_bearer_token(request: Request) -> None:
    expected = (os.getenv("RADILENS_INFERENCE_TOKEN") or "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service token is not configured.",
        )
    auth = request.headers.get("authorization") or ""
    if not auth.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )
    token = auth[7:].strip()
    if not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )


def _verify_approval(approval_raw: str | None, image_sha256: str) -> tuple[bool, bool]:
    """Verify required HMAC-signed, digest-bound human-review approval payload."""
    if not approval_raw:
        return False, False
    secret = (os.getenv("RADILENS_REVIEW_SIGNING_SECRET") or "").strip()
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="Human-review approval signing secret is not configured.",
        )
    try:
        payload = json.loads(approval_raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid approval JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Approval payload must be a JSON object.")
    if payload.get("sha256") != image_sha256:
        raise HTTPException(status_code=403, detail="Approval digest mismatch.")

    sig = payload.get("signature")
    if not isinstance(sig, str) or not sig:
        raise HTTPException(status_code=403, detail="Missing approval signature.")
    unsigned = {k: v for k, v in payload.items() if k not in ("signature", "signature_alg")}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_sig = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(status_code=403, detail="Invalid approval signature.")

    return bool(payload.get("trusted_reviewed_input")), bool(payload.get("auto_validated_input"))


async def _read_bounded_upload(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded image exceeds maximum allowed size ({max_bytes} bytes).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _cleanup_request_artifacts(outputs_dir: Path, prefix: str) -> None:
    for sub in ("segmentation", "xai"):
        d = outputs_dir / sub
        if not d.is_dir():
            continue
        for p in d.glob(f"{prefix}_*"):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def _build_result_zip(outputs_dir: Path, result: AnalysisResponse) -> io.BytesIO:
    prefix = result.request_id
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("analysis_response.json", result.model_dump_json())

        seg_dir = outputs_dir / "segmentation"
        for suffix in _PNG_SUFFIXES_SEG:
            p = seg_dir / f"{prefix}{suffix}"
            if p.is_file():
                zf.write(p, arcname=f"segmentation/{p.name}")

        xai_dir = outputs_dir / "xai"
        if xai_dir.is_dir():
            for p in xai_dir.glob(f"{prefix}_*.png"):
                if p.is_file():
                    zf.write(p, arcname=f"xai/{p.name}")

    buf.seek(0)
    return buf


app = FastAPI(title="RadiLens Standalone Inference Service", version="1.0.0")


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "device": pipeline.config.device_preference,
        "models_registered": len(pipeline.registry.supported_models),
    }


@app.post("/validate_image", dependencies=[Depends(_require_bearer_token)])
async def validate_image(file: UploadFile = File(...)) -> dict[str, Any]:
    pipeline = get_pipeline()
    raw_bytes = await _read_bounded_upload(file, pipeline.config.max_image_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    validation, img = validate_and_load_image(raw_bytes, config=pipeline.config)
    if not validation.valid or img is None:
        return {
            "accepted": False,
            "review_status": "rejected",
            "validated_sha256": None,
            "validation_source": "auto_policy",
            "method": pipeline.AUTO_VALIDATION_METHOD,
            "policy_version": pipeline.AUTO_VALIDATION_POLICY_VERSION,
            "user_message": validation.error or "Uploaded image failed technical validation.",
        }
    try:
        decision = pipeline.validate_uploaded_image(img, sha256=sha256)
        return {
            "accepted": decision.accepted,
            "review_status": decision.review_status,
            "validated_sha256": decision.validated_sha256,
            "validation_source": decision.validation_source,
            "method": decision.method,
            "policy_version": decision.policy_version,
            "user_message": decision.user_message,
        }
    finally:
        img.close()


@app.post("/analyze", dependencies=[Depends(_require_bearer_token)])
async def analyze(
    file: UploadFile = File(...),
    options: str = Form(...),
    approval: str | None = Form(None),
) -> Response:
    pipeline = get_pipeline()
    raw_bytes = await _read_bounded_upload(file, pipeline.config.max_image_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        req = AnalysisRequest.model_validate_json(options)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid AnalysisRequest: {sanitize_error_message(exc, 'parse_options')}",
        ) from exc

    trusted_reviewed = False
    auto_validated = False
    if approval:
        trusted_reviewed, auto_validated = _verify_approval(approval, sha256)
    else:
        validation, img = validate_and_load_image(raw_bytes, config=pipeline.config)
        if not validation.valid or img is None:
            raise HTTPException(status_code=422, detail=validation.error or "Invalid image.")
        try:
            decision = pipeline.validate_uploaded_image(img, sha256=sha256)
            if not decision.accepted:
                raise HTTPException(status_code=422, detail=decision.user_message)
            auto_validated = True
        finally:
            img.close()

    request_id: str | None = None
    try:
        result = pipeline.analyze(
            raw_bytes,
            req,
            trusted_reviewed_input=trusted_reviewed,
            auto_validated_input=auto_validated,
        )
        request_id = result.request_id
        zip_buf = _build_result_zip(Path(pipeline.config.outputs_dir), result)
        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{request_id}.zip"'},
        )
    finally:
        if request_id:
            _cleanup_request_artifacts(Path(pipeline.config.outputs_dir), request_id)
