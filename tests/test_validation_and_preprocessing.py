"""Tests for decoded-content image validation and configurable preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.config import EngineConfig
from backend.ml.preprocessing import prepare_classifier_inputs, preprocess_rgb_batch
from backend.ml.validation import validate_and_load_image
from backend.schemas import PreprocessingSpec


def test_valid_png_and_jpeg_accepted(
    synthetic_png_bytes: bytes,
    synthetic_jpeg_bytes: bytes,
) -> None:
    res_png, img_png = validate_and_load_image(synthetic_png_bytes)
    assert res_png.valid is True
    assert res_png.detected_format == "PNG"
    assert (res_png.original_width, res_png.original_height) == (320, 240)
    assert img_png is not None and img_png.mode == "RGB"

    res_jpg, img_jpg = validate_and_load_image(synthetic_jpeg_bytes)
    assert res_jpg.valid is True
    assert res_jpg.detected_format == "JPEG"
    assert img_jpg is not None


def test_mismatched_extension_with_valid_png_still_validated_by_content(
    tmp_path: Path,
    synthetic_png_bytes: bytes,
) -> None:
    fake_ext = tmp_path / "actually_a_png.bmp"
    fake_ext.write_bytes(synthetic_png_bytes)
    res, img = validate_and_load_image(fake_ext)
    assert res.valid is True
    assert res.detected_format == "PNG"
    assert img is not None


def test_corrupt_empty_unsupported_and_oversized_images_rejected(tmp_path: Path) -> None:
    # Empty
    res_empty, img_empty = validate_and_load_image(b"")
    assert res_empty.valid is False and img_empty is None

    # Corrupt bytes disguised as .jpg
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not a real jpeg file at all")
    res_corrupt, img_corrupt = validate_and_load_image(corrupt_path)
    assert res_corrupt.valid is False and img_corrupt is None

    # Unsupported BMP format
    bmp_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(bmp_buf, format="BMP")
    res_bmp, img_bmp = validate_and_load_image(bmp_buf.getvalue())
    assert res_bmp.valid is False
    assert "Unsupported decoded format" in (res_bmp.error or "")
    assert img_bmp is None

    # Exceeds max_image_bytes
    tiny_cfg = EngineConfig(max_image_bytes=10)
    res_big, _ = validate_and_load_image(b"x" * 20, config=tiny_cfg)
    assert res_big.valid is False
    assert "exceeds limit" in (res_big.error or "")


def test_exif_orientation_normalized() -> None:
    img = Image.new("RGB", (40, 20), color=(200, 100, 50))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees CW -> transposed size becomes (20, 40)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    res, out = validate_and_load_image(buf.getvalue())
    assert res.valid is True
    assert res.exif_transposed is True
    assert out is not None and out.size == (20, 40)


def test_preprocessing_outputs_and_batch_consistency(synthetic_image: Image.Image) -> None:
    for strategy in ("direct_bilinear", "resize_256_center_crop_224"):
        spec = PreprocessingSpec(resize_strategy=strategy)  # type: ignore[arg-type]
        tensor, rgb_224, transform = prepare_classifier_inputs(synthetic_image, spec)
        assert transform.classifier_width == 224 and transform.classifier_height == 224
        assert tensor.shape == (1, 3, 224, 224)
        assert torch.isfinite(tensor).all()
        assert rgb_224.shape == (224, 224, 3)
        assert rgb_224.min() >= 0.0 and rgb_224.max() <= 1.0

        # Batch wrapper from uint8 rgb_224 must match normalized tensor closely
        uint8_rgb = np.clip(rgb_224 * 255.0, 0, 255).astype(np.uint8)
        batch_t = preprocess_rgb_batch(uint8_rgb[None, ...], spec)
        assert batch_t.shape == (1, 3, 224, 224)
        assert np.allclose(batch_t.numpy(), tensor.numpy(), atol=1e-2)
