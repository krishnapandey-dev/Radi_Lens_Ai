"""Remote Hugging Face Space inference adapter for lightweight API hosting (e.g., Render free tier).

Routes image validation, standard analysis, and deep analysis to the private
Gradio Space via ``gradio_client`` without importing PyTorch or loading ML
weights locally.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import logging
import os
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.security import sanitize_error_message
from backend.schemas import AnalysisRequest, AnalysisResponse, PreprocessingSpec

logger = logging.getLogger("radilens.remote_hf")


@dataclass(frozen=True)
class StaticModelRegistration:
    """Torch-free static metadata matching ModelRegistration for API endpoints."""

    model_id: str
    display_name: str
    checkpoint_filename: str
    expected_sha256: str
    default_threshold: float
    model_version: str
    preprocessing: PreprocessingSpec
    timm_model_name: str | None = None


_STATIC_REGISTRATIONS: dict[str, StaticModelRegistration] = {
    "resnet18": StaticModelRegistration(
        model_id="resnet18",
        display_name="ResNet18",
        checkpoint_filename="resnet18_pneumonia_full_dataset.pth",
        expected_sha256="1b219c5edff84478f63c49563b8bd83b181d510c770aa5c1ba005c6f3bd2b94a",
        default_threshold=0.50,
        model_version="resnet18_pneumonia_full_dataset_ep4",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "Checkpoint confirms image_size=224. Resize and ImageNet normalization are "
                "provisional pending verification of original training transforms."
            ),
        ),
    ),
    "densenet121": StaticModelRegistration(
        model_id="densenet121",
        display_name="DenseNet121",
        checkpoint_filename="densenet121_pneumonia_full_dataset.pth",
        expected_sha256="a878b90ea93b6d413655798bd94b6b43e5bbee3cc99eef6fe04602560239d3c9",
        default_threshold=0.40,
        model_version="densenet121_pneumonia_full_dataset_ep5",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "Checkpoint confirms image_size=224 and threshold=0.40. Resize and ImageNet "
                "normalization are provisional pending verification of original training transforms."
            ),
        ),
    ),
    "vgg16": StaticModelRegistration(
        model_id="vgg16",
        display_name="VGG16",
        checkpoint_filename="vgg16_pneumonia_full_dataset.pth",
        expected_sha256="7872ed4b35adf718ce7d6c8e8322af9a3cc4594103762823f37532944e90bf57",
        default_threshold=0.50,
        model_version="vgg16_pneumonia_full_dataset_ep4",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "VGG16 classifier.0 expects 25088 features (512x7x7 -> 224x224 input). "
                "Threshold=0.50 and normalization are provisional."
            ),
        ),
    ),
    "davit_tiny": StaticModelRegistration(
        model_id="davit_tiny",
        display_name="DaViT-Tiny",
        checkpoint_filename="davit_tiny_pneumonia_full_dataset.pth",
        expected_sha256="2b5dd547e7987d3f3377f4414858ce80fe062c6a5c468b551310d2661d31851c",
        default_threshold=0.50,
        model_version="davit_tiny_pneumonia_full_dataset_ep4",
        timm_model_name="davit_tiny.msft_in1k",
        preprocessing=PreprocessingSpec(
            input_size=(224, 224),
            provenance="provisional",
            notes=(
                "Checkpoint confirms model_name=davit_tiny.msft_in1k, image_size=224, threshold=0.50. "
                "Resize and ImageNet normalization are provisional."
            ),
        ),
    ),
}


class StaticModelRegistry:
    """Torch-free model registry exposing supported model metadata."""

    def __init__(self, registrations: dict[str, StaticModelRegistration] | None = None) -> None:
        self._registrations = dict(registrations or _STATIC_REGISTRATIONS)

    @property
    def supported_models(self) -> list[str]:
        return list(self._registrations.keys())

    def get_registration(self, model_id: str) -> StaticModelRegistration:
        if model_id not in self._registrations:
            raise KeyError(
                f"Unsupported model_id '{model_id}'. Supported: {self.supported_models}"
            )
        return self._registrations[model_id]


@dataclass(frozen=True)
class RemoteUploadValidationDecision:
    """Result of remote upload screening via HF Space /validate_image."""

    accepted: bool
    review_status: str
    validated_sha256: str | None
    user_message: str
    validation_source: str
    method: str | None
    policy_version: str | None


class RemoteHuggingFacePipeline:
    """Drop-in replacement for RadiLensPipeline that delegates ML work to Hugging Face."""

    is_remote: bool = True
    runtime_device: str = "remote_hf"
    AUTO_VALIDATION_METHOD: str = "cxr_auto_validation_v1"
    AUTO_VALIDATION_POLICY_VERSION: str = "2026-12-08.v1"

    def __init__(
        self,
        *,
        space_id: str,
        hf_token: str | None,
        config: EngineConfig | None = None,
        review_signing_secret: str | None = None,
        timeout_seconds: float = 180.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.space_id = space_id
        self._hf_token = hf_token
        self.config = config or get_default_config()
        self._review_signing_secret = review_signing_secret
        self._timeout_seconds = timeout_seconds
        self._client_factory = client_factory
        self.registry = StaticModelRegistry()
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory(self.space_id, token=self._hf_token)
            return self._client
        from gradio_client import Client

        self._client = Client(self.space_id, token=self._hf_token)
        return self._client

    def _reset_client(self) -> None:
        self._client = None

    @staticmethod
    def _coerce_json_dict(raw: Any) -> dict[str, Any]:
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object from remote inference, got {type(raw).__name__}.")
        return raw

    def _build_approval_payload(
        self,
        *,
        trusted_reviewed_input: bool,
        auto_validated_input: bool,
        image_bytes: bytes,
    ) -> dict[str, Any] | None:
        # Automatically accepted uploads pass approval=None; only human-reviewed inputs
        # carry a manual review / signed approval payload.
        if not trusted_reviewed_input:
            return None
        payload: dict[str, Any] = {
            "trusted_reviewed_input": bool(trusted_reviewed_input),
            "auto_validated_input": bool(auto_validated_input),
            "review_status": "approved" if trusted_reviewed_input else "auto_accepted",
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "issued_at": datetime.now(timezone.utc).isoformat(),
        }
        if self._review_signing_secret:
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            payload["signature"] = hmac.new(
                self._review_signing_secret.encode("utf-8"),
                canonical,
                hashlib.sha256,
            ).hexdigest()
            payload["signature_alg"] = "hmac-sha256"
        return payload

    def _invoke_with_timeout(
        self,
        *args: Any,
        api_name: str,
        timeout_seconds: float,
    ) -> Any:
        client = self._get_client()
        if hasattr(client, "submit"):
            job = client.submit(*args, api_name=api_name)
            try:
                return job.result(timeout=timeout_seconds)
            except TimeoutError:
                if hasattr(job, "cancel"):
                    try:
                        job.cancel()
                    except Exception:
                        pass
                raise
        return client.predict(*args, api_name=api_name)

    def validate_uploaded_image(
        self,
        image: Image.Image,
        *,
        sha256: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> RemoteUploadValidationDecision:
        if raw_bytes is not None:
            image_b64 = base64.b64encode(raw_bytes).decode("ascii")
        else:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        try:
            raw = self._invoke_with_timeout(
                image_b64,
                api_name="/validate_image",
                timeout_seconds=min(self._timeout_seconds, 60.0),
            )
            data = self._coerce_json_dict(raw)
        except Exception as exc:
            self._reset_client()
            msg = sanitize_error_message(exc, "hf_validate_image")
            logger.warning("Remote /validate_image failed: %s", msg)
            return RemoteUploadValidationDecision(
                accepted=False,
                review_status="rejected",
                validated_sha256=None,
                user_message=f"Remote chest X-ray validation failed: {msg}",
                validation_source="remote_hf_error",
                method="gradio_validate_image",
                policy_version=None,
            )

        accepted = bool(data.get("accepted", data.get("valid", False)))
        raw_review_status = str(
            data.get("review_status") or ("auto_accepted" if accepted else "rejected")
        )
        review_status = (
            raw_review_status
            if (not accepted or raw_review_status in ("auto_accepted", "approved"))
            else "auto_accepted"
        )
        validated_sha256 = data.get("validated_sha256") or (sha256 if accepted else None)
        user_message = str(
            data.get("user_message")
            or data.get("message")
            or data.get("detail")
            or (
                "Automated chest X-ray screening passed."
                if accepted
                else "Uploaded image did not pass chest X-ray screening."
            )
        )
        raw_source = str(data.get("validation_source") or "auto_policy")
        validation_source = (
            raw_source
            if raw_source in ("auto_policy", "human_reviewer", "pending")
            else ("auto_policy" if accepted else "pending")
        )
        return RemoteUploadValidationDecision(
            accepted=accepted,
            review_status=review_status,
            validated_sha256=validated_sha256,
            user_message=user_message,
            validation_source=validation_source,
            method=self.AUTO_VALIDATION_METHOD if accepted else (str(data.get("method")) if data.get("method") else None),
            policy_version=self.AUTO_VALIDATION_POLICY_VERSION if accepted else (str(data.get("policy_version")) if data.get("policy_version") else None),
        )

    def _materialize_artifacts(self, artifacts: dict[str, Any], request_id: str) -> None:
        outputs_root = Path(self.config.outputs_dir).resolve()
        seg_dir = outputs_root / "segmentation"
        xai_dir = outputs_root / "xai"
        seg_dir.mkdir(parents=True, exist_ok=True)
        xai_dir.mkdir(parents=True, exist_ok=True)

        for raw_rel_path, b64_payload in artifacts.items():
            if not isinstance(raw_rel_path, str) or not isinstance(b64_payload, str):
                continue
            rel = raw_rel_path.replace("\\", "/").lstrip("/")
            if rel.startswith("outputs/"):
                rel = rel[len("outputs/"):]

            if rel.startswith("segmentation/") or rel.startswith("xai/"):
                target = (outputs_root / rel).resolve()
                if not target.is_relative_to(outputs_root):
                    logger.warning("Skipping unsafe remote artifact path: %s", raw_rel_path)
                    continue
            else:
                name = Path(rel).name
                if any(
                    name.endswith(suffix)
                    for suffix in (
                        "_combined_mask.png",
                        "_left_mask.png",
                        "_right_mask.png",
                        "_lung_focused.png",
                    )
                ) or name == f"{request_id}_overlay.png":
                    target = (seg_dir / name).resolve()
                else:
                    target = (xai_dir / name).resolve()

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64_payload))

    def analyze(
        self,
        image_bytes: bytes,
        request: AnalysisRequest,
        *,
        trusted_reviewed_input: bool = False,
        auto_validated_input: bool = False,
        progress_callback: Callable[[int, str, int | None, int | None], None] | None = None,
    ) -> AnalysisResponse:
        if progress_callback is not None:
            progress_callback("Waiting for remote GPU", 18, 0, 0)

        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        options = request.model_dump(mode="json")
        approval = self._build_approval_payload(
            trusted_reviewed_input=trusted_reviewed_input,
            auto_validated_input=auto_validated_input,
            image_bytes=image_bytes,
        )

        try:
            raw = self._invoke_with_timeout(
                image_b64,
                options,
                approval,
                api_name="/analyze",
                timeout_seconds=self._timeout_seconds,
            )
            payload = self._coerce_json_dict(raw)
        except TimeoutError as exc:
            self._reset_client()
            logger.warning("Remote /analyze timed out after %.1fs", self._timeout_seconds)
            raise TimeoutError(
                f"Remote Hugging Face inference timed out after {self._timeout_seconds:.0f}s."
            ) from exc
        except Exception as exc:
            self._reset_client()
            msg = sanitize_error_message(exc, "hf_analyze")
            logger.warning(
                "Remote /analyze failed (%s): %s",
                type(exc).__name__,
                msg,
                exc_info=True,
            )
            detail = f"{type(exc).__name__}: {msg}" if msg and msg != type(exc).__name__ else type(exc).__name__
            raise RuntimeError(
                f"Remote Hugging Face inference failed: {detail}"
            ) from exc

        result_data = payload.get("result")
        if result_data is None:
            raise ValueError("Remote Hugging Face /analyze response missing 'result' object.")
        result = AnalysisResponse.model_validate(result_data)

        artifacts = payload.get("artifacts") or {}
        if isinstance(artifacts, dict) and artifacts:
            self._materialize_artifacts(artifacts, result.request_id)

        if progress_callback is not None:
            progress_callback(
                "Remote GPU inference complete",
                88,
                len([p for p in result.predictions.values() if p.status == "success"]),
                len([e for e in result.explanations if e.status == "success"]),
            )
        return result


class RemoteHTTPPipeline:
    """HTTPX-based adapter for standalone Cloud Run CPU inference service."""

    is_remote: bool = True
    runtime_device: str = "remote_http"
    metadata_source: str = "RemoteHTTPInferenceService"
    AUTO_VALIDATION_METHOD: str = "cxr_auto_validation_v1"
    AUTO_VALIDATION_POLICY_VERSION: str = "2026-12-08.v1"
    MAX_ZIP_BYTES: int = 100 * 1024 * 1024
    MAX_UNCOMPRESSED_ZIP_BYTES: int = 200 * 1024 * 1024

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        config: EngineConfig | None = None,
        review_signing_secret: str | None = None,
        timeout_seconds: float = 600.0,
        http_client: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self.config = config or get_default_config()
        self._review_signing_secret = review_signing_secret
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._cloud_run_credentials = None
        self._cloud_run_auth_lock = Lock()
        key_json = os.getenv("RADILENS_CLOUD_RUN_INVOKER_CREDENTIALS")
        if key_json:
            from google.oauth2.service_account import IDTokenCredentials

            if not self.base_url.startswith("https://"):
                raise ValueError("Cloud Run IAM authentication requires an HTTPS inference URL.")
            account = json.loads(key_json)
            if account.get("token_uri") != "https://oauth2.googleapis.com/token":
                raise ValueError("Cloud Run invoker credentials require Google's OAuth endpoint.")
            self._cloud_run_credentials = IDTokenCredentials.from_service_account_info(
                account, target_audience=self.base_url
            )
        self.registry = StaticModelRegistry()

    def _get_http_client(self) -> Any:
        if self._http_client is not None:
            return self._http_client
        import httpx

        return httpx.Client(
            timeout=httpx.Timeout(
                connect=10.0,
                read=self._timeout_seconds,
                write=30.0,
                pool=10.0,
            )
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}"}
        credentials = self._cloud_run_credentials
        if credentials is not None:
            from google.auth.transport.requests import Request

            with self._cloud_run_auth_lock:
                if not credentials.valid:
                    credentials.refresh(Request())
                headers["X-Serverless-Authorization"] = f"Bearer {credentials.token}"
        return headers

    def _build_approval_payload(
        self,
        *,
        trusted_reviewed_input: bool,
        image_bytes: bytes,
    ) -> dict[str, Any] | None:
        if not trusted_reviewed_input:
            return None
        payload: dict[str, Any] = {
            "trusted_reviewed_input": True,
            "auto_validated_input": False,
            "review_status": "approved",
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "issued_at": datetime.now(timezone.utc).isoformat(),
        }
        if self._review_signing_secret:
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            payload["signature"] = hmac.new(
                self._review_signing_secret.encode("utf-8"),
                canonical,
                hashlib.sha256,
            ).hexdigest()
            payload["signature_alg"] = "hmac-sha256"
        return payload

    def validate_uploaded_image(
        self,
        image: Image.Image,
        *,
        sha256: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> RemoteUploadValidationDecision:
        if raw_bytes is None:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            upload_bytes = buf.getvalue()
        else:
            upload_bytes = raw_bytes

        client = self._get_http_client()
        close_after = self._http_client is None
        try:
            resp = client.post(
                f"{self.base_url}/validate_image",
                headers=self._headers(),
                files={"file": ("radiograph.png", upload_bytes, "application/octet-stream")},
                timeout=min(self._timeout_seconds, 60.0),
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            msg = sanitize_error_message(exc, "http_validate_image")
            logger.warning("Remote HTTP /validate_image failed: %s", msg)
            return RemoteUploadValidationDecision(
                accepted=False,
                review_status="rejected",
                validated_sha256=None,
                user_message=f"Remote chest X-ray validation failed: {msg}",
                validation_source="pending",
                method=None,
                policy_version=None,
            )
        finally:
            if close_after:
                client.close()

        accepted = data.get("accepted") is True
        review_status = data.get("review_status")
        validated_sha256 = data.get("validated_sha256")
        validation_source = data.get("validation_source")
        method = data.get("method")
        policy_version = data.get("policy_version")

        is_valid = (
            accepted
            and review_status == "auto_accepted"
            and isinstance(validated_sha256, str)
            and bool(validated_sha256)
            and (sha256 is None or validated_sha256 == sha256)
            and validation_source == "auto_policy"
            and method == self.AUTO_VALIDATION_METHOD
            and policy_version == self.AUTO_VALIDATION_POLICY_VERSION
        )
        if not is_valid:
            return RemoteUploadValidationDecision(
                accepted=False,
                review_status="rejected",
                validated_sha256=None,
                user_message=str(
                    data.get("user_message")
                    or "Uploaded image did not pass chest X-ray screening."
                ),
                validation_source="pending",
                method=None,
                policy_version=None,
            )
        return RemoteUploadValidationDecision(
            accepted=True,
            review_status="auto_accepted",
            validated_sha256=validated_sha256,
            user_message=str(
                data.get("user_message") or "Automated chest X-ray screening passed."
            ),
            validation_source="auto_policy",
            method=self.AUTO_VALIDATION_METHOD,
            policy_version=self.AUTO_VALIDATION_POLICY_VERSION,
        )

    def _extract_zip_artifacts(self, zip_path: Path) -> AnalysisResponse:
        outputs_root = Path(self.config.outputs_dir).resolve()
        (outputs_root / "segmentation").mkdir(parents=True, exist_ok=True)
        (outputs_root / "xai").mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, mode="r") as zf:
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > self.MAX_UNCOMPRESSED_ZIP_BYTES:
                raise ValueError("Remote inference ZIP uncompressed size exceeded limit.")
            if "analysis_response.json" not in zf.namelist():
                raise ValueError("Remote inference ZIP missing analysis_response.json.")
            result = AnalysisResponse.model_validate_json(zf.read("analysis_response.json"))
            prefix = result.request_id
            for info in zf.infolist():
                if info.is_dir() or info.filename == "analysis_response.json":
                    continue
                rel = info.filename.replace("\\", "/").lstrip("/")
                name = Path(rel).name
                if not name.startswith(f"{prefix}_") or not rel.endswith(".png"):
                    continue
                if not (rel.startswith("segmentation/") or rel.startswith("xai/")):
                    continue
                target = (outputs_root / rel).resolve()
                if not target.is_relative_to(outputs_root):
                    logger.warning("Skipping unsafe ZIP artifact path: %s", info.filename)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info.filename))
        return result

    def analyze(
        self,
        image_bytes: bytes,
        request: AnalysisRequest,
        *,
        trusted_reviewed_input: bool = False,
        auto_validated_input: bool = False,
        progress_callback: Callable[[str, int, int | None, int | None], None] | None = None,
    ) -> AnalysisResponse:
        if progress_callback is not None:
            progress_callback("Waiting for remote inference service", 18, 0, 0)

        approval = self._build_approval_payload(
            trusted_reviewed_input=trusted_reviewed_input,
            image_bytes=image_bytes,
        )
        form_data: dict[str, str] = {"options": request.model_dump_json()}
        if approval is not None:
            form_data["approval"] = json.dumps(approval)

        client = self._get_http_client()
        close_after = self._http_client is None
        tmp_zip = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
        tmp_zip_path = Path(tmp_zip.name)
        written = 0
        try:
            with client.stream(
                "POST",
                f"{self.base_url}/analyze",
                headers=self._headers(),
                files={"file": ("radiograph.png", image_bytes, "application/octet-stream")},
                data=form_data,
            ) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes():
                    written += len(chunk)
                    if written > self.MAX_ZIP_BYTES:
                        raise ValueError("Remote inference response exceeded maximum allowed size.")
                    tmp_zip.write(chunk)
            tmp_zip.close()
            result = self._extract_zip_artifacts(tmp_zip_path)
        except Exception as exc:
            tmp_zip.close()
            msg = sanitize_error_message(exc, "http_analyze")
            logger.warning("Remote HTTP /analyze failed (%s): %s", type(exc).__name__, msg, exc_info=True)
            detail = f"{type(exc).__name__}: {msg}" if msg and msg != type(exc).__name__ else type(exc).__name__
            raise RuntimeError(f"Remote HTTP inference failed: {detail}") from exc
        finally:
            tmp_zip_path.unlink(missing_ok=True)
            if close_after:
                client.close()
        if progress_callback is not None:
            progress_callback(
                "Remote inference complete",
                88,
                len([p for p in result.predictions.values() if p.status == "success"]),
                len([e for e in result.explanations if e.status == "success"]),
            )
        return result
