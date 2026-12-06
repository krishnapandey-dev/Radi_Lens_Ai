"""Decoded-content image validation and orientation normalization."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import EngineConfig, get_default_config
from backend.schemas import ValidationResult


SUPPORTED_FORMATS = {"JPEG", "PNG"}


def validate_and_load_image(
    source: Path | str | bytes,
    config: EngineConfig | None = None,
) -> tuple[ValidationResult, Image.Image | None]:
    """Validate an image by decoding its actual content rather than trusting its filename.

    Supports JPEG, JPG (decoded format JPEG), and PNG. Normalizes EXIF orientation.
    """
    cfg = config or get_default_config()

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                return ValidationResult(valid=False, error=f"Image file not found: {path}"), None
            raw_bytes = path.read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            raw_bytes = bytes(source)
        else:
            return ValidationResult(
                valid=False,
                error=f"Unsupported image source type: {type(source).__name__}",
            ), None
    except Exception as exc:
        return ValidationResult(valid=False, error=f"Failed to read image bytes: {exc}"), None

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        return ValidationResult(valid=False, file_size_bytes=0, error="Image payload is empty."), None
    if size_bytes > cfg.max_image_bytes:
        return ValidationResult(
            valid=False,
            file_size_bytes=size_bytes,
            error=f"Image size ({size_bytes} bytes) exceeds limit ({cfg.max_image_bytes} bytes).",
        ), None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ValidationResult(
            valid=False,
            file_size_bytes=size_bytes,
            error=f"Corrupt or unrecognized image data: {exc}",
        ), None

    if detected_format not in SUPPORTED_FORMATS:
        return ValidationResult(
            valid=False,
            detected_format=detected_format or "UNKNOWN",
            file_size_bytes=size_bytes,
            error=f"Unsupported decoded format '{detected_format}'. Allowed: JPEG, PNG.",
        ), None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            if width <= 0 or height <= 0:
                return ValidationResult(
                    valid=False,
                    detected_format=detected_format,
                    file_size_bytes=size_bytes,
                    error=f"Invalid image dimensions: {width}x{height}.",
                ), None
            if width * height > cfg.max_image_pixels:
                return ValidationResult(
                    valid=False,
                    detected_format=detected_format,
                    original_width=width,
                    original_height=height,
                    file_size_bytes=size_bytes,
                    error=(
                        f"Image pixel count ({width * height}) exceeds limit "
                        f"({cfg.max_image_pixels})."
                    ),
                ), None

            exif = img.getexif()
            orientation = exif.get(274, 1) if exif else 1
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            norm_w, norm_h = rgb_img.size

            return (
                ValidationResult(
                    valid=True,
                    detected_format=detected_format,
                    original_width=norm_w,
                    original_height=norm_h,
                    color_mode=img.mode,
                    file_size_bytes=size_bytes,
                    exif_transposed=(orientation != 1),
                ),
                rgb_img,
            )
    except Exception as exc:
        return ValidationResult(
            valid=False,
            detected_format=detected_format,
            file_size_bytes=size_bytes,
            error=f"Failed to decode image pixels: {exc}",
        ), None
