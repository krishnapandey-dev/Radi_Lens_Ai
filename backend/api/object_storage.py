"""Private object storage abstraction (Cloudflare R2 + local dev) and quota guard."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import tempfile
from threading import RLock
from typing import Any, Literal, Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from backend.api.security import is_path_within

logger = logging.getLogger("radilens.api.storage")

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]")


class ObjectStorageError(RuntimeError):
    """Raised when an object storage operation fails."""


class ObjectNotFoundError(ObjectStorageError):
    """Raised when an expected object does not exist in storage."""


class StorageQuotaExceededError(RuntimeError):
    """Raised when an upload, artifact, report, or export exceeds configured storage budgets."""


@dataclass(frozen=True)
class ObjectStat:
    size_bytes: int
    content_type: str
    etag: str | None = None


def _safe_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip())
    if not cleaned or cleaned in {".", ".."}:
        raise ObjectStorageError("Invalid storage key segment.")
    return cleaned[:96]


def validate_object_key(key: str) -> str:
    """Reject empty keys, leading slashes, backslashes, or path traversal segments."""
    if not key or key.startswith("/") or "\\" in key or "\x00" in key:
        raise ObjectStorageError("Malformed storage object key.")
    parts = key.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        raise ObjectStorageError("Storage object key contains unsafe path segments.")
    return key


def build_upload_key(user_id: str, upload_id: str, ext: str) -> str:
    return validate_object_key(
        f"users/{_safe_segment(user_id)}/uploads/{_safe_segment(upload_id)}.{_safe_segment(ext)}"
    )


def build_artifact_key(user_id: str, analysis_id: str, artifact_id: str, filename: str) -> str:
    return validate_object_key(
        f"users/{_safe_segment(user_id)}/analyses/{_safe_segment(analysis_id)}/artifacts/{_safe_segment(artifact_id)}_{_safe_segment(filename)}"
    )


def build_report_key(user_id: str, report_id: str, *, version: str | None = None) -> str:
    suffix = f"_{_safe_segment(version)}" if version else ""
    return validate_object_key(
        f"users/{_safe_segment(user_id)}/reports/{_safe_segment(report_id)}{suffix}.pdf"
    )


class ObjectStorage(Protocol):
    """Common private binary object storage interface."""

    provider_name: Literal["r2", "local"]

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> int: ...
    def put_file(self, key: str, path: Path, *, content_type: str) -> int: ...
    def get_bytes(self, key: str) -> bytes: ...
    def iter_stream(self, key: str, chunk_size: int = 65536) -> Iterator[bytes]: ...
    def head_object(self, key: str) -> ObjectStat | None: ...
    def exists(self, key: str) -> bool: ...
    def delete_object(self, key: str) -> bool: ...
    @contextmanager
    def materialize_temp_file(self, key: str, *, suffix: str = "") -> Iterator[Path]: ...


class R2ObjectStorage:
    """Private Cloudflare R2 S3-compatible object storage (never falls back to local disk)."""

    provider_name: Literal["r2", "local"] = "r2"

    def __init__(
        self,
        *,
        bucket_name: str,
        access_key_id: str,
        secret_access_key: str,
        endpoint_url: str,
        client: Any | None = None,
    ) -> None:
        self.bucket_name = bucket_name
        self._client = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

    @staticmethod
    def _is_not_found(exc: ClientError) -> bool:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        return code in {"NoSuchKey", "404", "NotFound"} or status == 404

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> int:
        clean_key = validate_object_key(key)
        try:
            self._client.put_object(
                Bucket=self.bucket_name,
                Key=clean_key,
                Body=data,
                ContentType=content_type,
            )
            return len(data)
        except (ClientError, BotoCoreError) as exc:
            raise ObjectStorageError(f"R2 upload failed for '{clean_key}'.") from exc

    def put_file(self, key: str, path: Path, *, content_type: str) -> int:
        clean_key = validate_object_key(key)
        if not path.is_file():
            raise ObjectNotFoundError(f"Local source file missing for upload: {path.name}")
        size = path.stat().st_size
        try:
            with path.open("rb") as fh:
                self._client.put_object(
                    Bucket=self.bucket_name,
                    Key=clean_key,
                    Body=fh,
                    ContentType=content_type,
                )
            return size
        except (ClientError, BotoCoreError, OSError) as exc:
            raise ObjectStorageError(f"R2 file upload failed for '{clean_key}'.") from exc

    def get_bytes(self, key: str) -> bytes:
        clean_key = validate_object_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket_name, Key=clean_key)
            body = resp["Body"]
            try:
                return body.read()
            finally:
                body.close()
        except ClientError as exc:
            if self._is_not_found(exc):
                raise ObjectNotFoundError(f"Object '{clean_key}' not found in R2.") from exc
            raise ObjectStorageError(f"R2 read failed for '{clean_key}'.") from exc
        except BotoCoreError as exc:
            raise ObjectStorageError(f"R2 read failed for '{clean_key}'.") from exc

    def iter_stream(self, key: str, chunk_size: int = 65536) -> Iterator[bytes]:
        clean_key = validate_object_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket_name, Key=clean_key)
        except ClientError as exc:
            if self._is_not_found(exc):
                raise ObjectNotFoundError(f"Object '{clean_key}' not found in R2.") from exc
            raise ObjectStorageError(f"R2 stream failed for '{clean_key}'.") from exc
        except BotoCoreError as exc:
            raise ObjectStorageError(f"R2 stream failed for '{clean_key}'.") from exc

        body = resp["Body"]

        def _gen() -> Iterator[bytes]:
            try:
                while True:
                    chunk = body.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
            finally:
                body.close()

        return _gen()

    def head_object(self, key: str) -> ObjectStat | None:
        clean_key = validate_object_key(key)
        try:
            resp = self._client.head_object(Bucket=self.bucket_name, Key=clean_key)
            return ObjectStat(
                size_bytes=int(resp.get("ContentLength", 0)),
                content_type=str(resp.get("ContentType", "application/octet-stream")),
                etag=str(resp["ETag"]).strip('"') if resp.get("ETag") else None,
            )
        except ClientError as exc:
            if self._is_not_found(exc):
                return None
            raise ObjectStorageError(f"R2 head failed for '{clean_key}'.") from exc
        except BotoCoreError as exc:
            raise ObjectStorageError(f"R2 head failed for '{clean_key}'.") from exc

    def exists(self, key: str) -> bool:
        return self.head_object(key) is not None

    def delete_object(self, key: str) -> bool:
        clean_key = validate_object_key(key)
        try:
            self._client.delete_object(Bucket=self.bucket_name, Key=clean_key)
            return True
        except (ClientError, BotoCoreError) as exc:
            raise ObjectStorageError(f"R2 delete failed for '{clean_key}'.") from exc

    @contextmanager
    def materialize_temp_file(self, key: str, *, suffix: str = "") -> Iterator[Path]:
        clean_key = validate_object_key(key)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_path = Path(tmp.name)
        try:
            for chunk in self.iter_stream(clean_key):
                tmp.write(chunk)
            tmp.flush()
            tmp.close()
            yield tmp_path
        finally:
            try:
                if not tmp.closed:
                    tmp.close()
            finally:
                tmp_path.unlink(missing_ok=True)


class LocalObjectStorage:
    """Explicit development/test-only local filesystem implementation of ObjectStorage."""

    provider_name: Literal["r2", "local"] = "local"

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        clean_key = validate_object_key(key)
        target = self.root_dir / clean_key
        if not is_path_within(target, self.root_dir):
            raise ObjectStorageError("Resolved path escaped storage root.")
        return target

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> int:
        del content_type
        target = self._resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return len(data)

    def put_file(self, key: str, path: Path, *, content_type: str) -> int:
        del content_type
        if not path.is_file():
            raise ObjectNotFoundError(f"Local source file missing: {path.name}")
        data = path.read_bytes()
        return self.put_bytes(key, data, content_type="application/octet-stream")

    def get_bytes(self, key: str) -> bytes:
        target = self._resolve(key)
        if not target.is_file():
            raise ObjectNotFoundError(f"Object '{key}' not found in local storage.")
        return target.read_bytes()

    def iter_stream(self, key: str, chunk_size: int = 65536) -> Iterator[bytes]:
        target = self._resolve(key)
        if not target.is_file():
            raise ObjectNotFoundError(f"Object '{key}' not found in local storage.")

        def _gen() -> Iterator[bytes]:
            with target.open("rb") as fh:
                while chunk := fh.read(chunk_size):
                    yield chunk

        return _gen()

    def head_object(self, key: str) -> ObjectStat | None:
        target = self._resolve(key)
        if not target.is_file():
            return None
        return ObjectStat(size_bytes=target.stat().st_size, content_type="application/octet-stream")

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def delete_object(self, key: str) -> bool:
        target = self._resolve(key)
        if not target.is_file():
            return False
        target.unlink()
        return True

    @contextmanager
    def materialize_temp_file(self, key: str, *, suffix: str = "") -> Iterator[Path]:
        data = self.get_bytes(key)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            tmp.close()
            yield tmp_path
        finally:
            try:
                if not tmp.closed:
                    tmp.close()
            finally:
                tmp_path.unlink(missing_ok=True)


class StorageQuotaManager:
    """Concurrency-safe storage budget reservation and reconciliation."""

    def __init__(self, *, per_user_budget_bytes: int, global_budget_bytes: int) -> None:
        self.per_user_budget_bytes = per_user_budget_bytes
        self.global_budget_bytes = global_budget_bytes
        self._lock = RLock()
        self._reserved_total = 0
        self._reserved_by_user: dict[str, int] = {}

    @contextmanager
    def reserve(self, store: Any, user_id: str, estimated_bytes: int) -> Iterator[None]:
        bytes_to_reserve = max(0, int(estimated_bytes))
        with self._lock:
            user_used, global_used = store.get_storage_totals(user_id)
            user_reserved = self._reserved_by_user.get(user_id, 0)
            if user_used + user_reserved + bytes_to_reserve > self.per_user_budget_bytes:
                raise StorageQuotaExceededError(
                    f"Per-user storage quota ({self.per_user_budget_bytes} bytes) exceeded."
                )
            if global_used + self._reserved_total + bytes_to_reserve > self.global_budget_bytes:
                raise StorageQuotaExceededError(
                    f"Global application storage budget ({self.global_budget_bytes} bytes) exceeded."
                )
            self._reserved_total += bytes_to_reserve
            self._reserved_by_user[user_id] = user_reserved + bytes_to_reserve
        try:
            yield
        finally:
            with self._lock:
                self._reserved_total = max(0, self._reserved_total - bytes_to_reserve)
                cur = self._reserved_by_user.get(user_id, 0) - bytes_to_reserve
                if cur <= 0:
                    self._reserved_by_user.pop(user_id, None)
                else:
                    self._reserved_by_user[user_id] = cur


def safe_delete_object_or_enqueue(
    store: Any,
    storage: ObjectStorage,
    key: str,
    *,
    reason: str,
) -> bool:
    """Attempt object deletion immediately; enqueue for recovery if deletion fails."""
    try:
        storage.delete_object(key)
        return True
    except Exception as exc:
        logger.warning("Object delete failed (%s) for key %s; enqueuing recovery: %s", reason, key, exc)
        if hasattr(store, "enqueue_object_deletion"):
            try:
                store.enqueue_object_deletion(key, reason=reason, last_error=str(exc))
            except Exception as q_exc:
                logger.warning("Failed to enqueue object deletion for %s: %s", key, q_exc)
        return False


def drain_pending_object_deletions(
    store: Any,
    storage: ObjectStorage,
    *,
    limit: int = 25,
) -> int:
    """Retry queued object deletions and resolve those that succeed."""
    if not hasattr(store, "list_pending_object_deletions"):
        return 0
    resolved = 0
    for item in store.list_pending_object_deletions(limit=limit):
        deletion_id = item["deletion_id"]
        storage_key = item["storage_key"]
        try:
            storage.delete_object(storage_key)
            store.mark_object_deletion_resolved(deletion_id)
            resolved += 1
        except Exception as exc:
            store.record_object_deletion_attempt(deletion_id, error=str(exc))
    return resolved
