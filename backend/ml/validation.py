"""Secure pre-decode image validation and EXIF orientation normalization."""

from __future__ import annotations

import io
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import EngineConfig, get_default_config
from backend.ml.security import sanitize_error_message
from backend.schemas import ValidationResult


SUPPORTED_FORMATS = {"JPEG", "PNG"}


def _check_dimensions(
    width: int,
    height: int,
    cfg: EngineConfig,
) -> str | None:
    if width <= 0 or height <= 0:
        return f"Invalid image dimensions: {width}x{height}."
    if width > cfg.max_image_width or height > cfg.max_image_height:
        return (
            f"Image dimensions ({width}x{height}) exceeds limit "
            f"({cfg.max_image_width}x{cfg.max_image_height})."
        )
    if width * height > cfg.max_image_pixels:
        return (
            f"Image pixel count ({width * height}) exceeds limit "
            f"({cfg.max_image_pixels})."
        )
    return None


def validate_and_load_image(
    source: Path | str | bytes,
    config: EngineConfig | None = None,
) -> tuple[ValidationResult, Image.Image | None]:
    """Validate an image safely before full pixel decoding.

    Sequence:
    1. Validate source type and file existence.
    2. Check file byte size BEFORE reading complete local file.
    3. Read bounded payload within max_image_bytes.
    4. Inspect image headers, encoded format, and dimensions BEFORE pixel decoding.
    5. Enforce decompression-bomb protection without disabling Pillow's global limits.
    6. Verify integrity, decode pixels, normalize EXIF orientation, and convert to RGB.
    """
    cfg = config or get_default_config()

    # 1-4. Source type, local stat pre-check, and bounded byte read
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            if not path.is_file():
                return ValidationResult(valid=False, error="Image file not found."), None
            stat_size = path.stat().st_size
            if stat_size == 0:
                return ValidationResult(valid=False, file_size_bytes=0, error="Image file is empty."), None
            if stat_size > cfg.max_image_bytes:
                return ValidationResult(
                    valid=False,
                    file_size_bytes=stat_size,
                    error=(
                        f"Image size ({stat_size} bytes) exceeds limit "
                        f"({cfg.max_image_bytes} bytes)."
                    ),
                ), None
            with path.open("rb") as f:
                raw_bytes = f.read(cfg.max_image_bytes + 1)
        except Exception as exc:
            return ValidationResult(
                valid=False,
                error=f"Failed to read image input: {sanitize_error_message(exc, 'image_read')}",
            ), None
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        return ValidationResult(
            valid=False,
            error=f"Unsupported image source type: {type(source).__name__}.",
        ), None

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        return ValidationResult(valid=False, file_size_bytes=0, error="Image payload is empty."), None
    if size_bytes > cfg.max_image_bytes:
        return ValidationResult(
            valid=False,
            file_size_bytes=size_bytes,
            error=(
                f"Image size ({size_bytes} bytes) exceeds limit "
                f"({cfg.max_image_bytes} bytes)."
            ),
        ), None

    # 5-9. Header inspection, format & dimension pre-checks, decompression-bomb guard, verify()
    detected_format: str | None = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                detected_format = (probe.format or "").upper() or None
                if detected_format not in SUPPORTED_FORMATS:
                    return ValidationResult(
                        valid=False,
                        detected_format=detected_format or "UNKNOWN",
                        file_size_bytes=size_bytes,
                        error=f"Unsupported decoded format '{detected_format or 'UNKNOWN'}'. Allowed: JPEG, PNG.",
                    ), None

                width, height = probe.size
                dim_err = _check_dimensions(width, height, cfg)
                if dim_err is not None:
                    return ValidationResult(
                        valid=False,
                        detected_format=detected_format,
                        original_width=width,
                        original_height=height,
                        file_size_bytes=size_bytes,
                        error=dim_err,
                    ), None

                probe.verify()
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        return ValidationResult(
            valid=False,
            detected_format=detected_format,
            file_size_bytes=size_bytes,
            error=f"Decompression bomb rejected: {sanitize_error_message(exc, 'image_bomb')}",
        ), None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ValidationResult(
            valid=False,
            detected_format=detected_format,
            file_size_bytes=size_bytes,
            error=f"Corrupt or unrecognized image data: {sanitize_error_message(exc, 'image_verify')}",
        ), None

    # 10-13. Decode pixels only after pre-decode checks pass, normalize EXIF, convert to RGB
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                encoded_w, encoded_h = img.size
                exif = img.getexif()
                orientation = exif.get(274, 1) if exif else 1
                transposed = ImageOps.exif_transpose(img)
                rgb_img = transposed.convert("RGB")
                norm_w, norm_h = rgb_img.size

                post_dim_err = _check_dimensions(norm_w, norm_h, cfg)
                if post_dim_err is not None:
                    return ValidationResult(
                        valid=False,
                        detected_format=detected_format,
                        encoded_width=encoded_w,
                        encoded_height=encoded_h,
                        original_width=norm_w,
                        original_height=norm_h,
                        file_size_bytes=size_bytes,
                        error=post_dim_err,
                    ), None

                return (
                    ValidationResult(
                        valid=True,
                        detected_format=detected_format,
                        encoded_width=encoded_w,
                        encoded_height=encoded_h,
                        original_width=norm_w,
                        original_height=norm_h,
                        color_mode=img.mode,
                        file_size_bytes=size_bytes,
                        exif_transposed=(orientation != 1),
                    ),
                    rgb_img,
                )
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        return ValidationResult(
            valid=False,
            detected_format=detected_format,
            file_size_bytes=size_bytes,
            error=f"Decompression bomb rejected during decode: {sanitize_error_message(exc, 'image_decode_bomb')}",
        ), None
    except Exception as exc:
        return ValidationResult(
            valid=False,
            detected_format=detected_format,
            file_size_bytes=size_bytes,
            error=f"Failed to decode image pixels: {sanitize_error_message(exc, 'image_decode')}",
        ), None
