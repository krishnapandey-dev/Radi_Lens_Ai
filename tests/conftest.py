"""Shared pytest fixtures for RadiLens V2 Phase 1 and Phase 1.1 tests."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EngineConfig
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter


def make_synthetic_chest_image(width: int = 320, height: int = 240) -> Image.Image:
    """Create a synthetic non-square chest-like radiograph for technical verification."""
    yy, xx = np.mgrid[0:height, 0:width]
    canvas = np.full((height, width), 175.0, dtype=np.float32)
    left_lung = ((xx - width * 0.34) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    right_lung = ((xx - width * 0.66) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    canvas[left_lung] = 45.0
    canvas[right_lung] = 55.0
    opacity = ((xx - width * 0.66) / (width * 0.06)) ** 2 + ((yy - height * 0.56) / (height * 0.07)) ** 2 <= 1.0
    canvas[opacity] = 115.0
    rng = np.random.default_rng(123)
    noisy = np.clip(canvas + rng.normal(0.0, 4.0, size=canvas.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, mode="L").convert("RGB")


@pytest.fixture(scope="session")
def synthetic_image() -> Image.Image:
    return make_synthetic_chest_image(320, 240)


@pytest.fixture(scope="session")
def synthetic_png_bytes(synthetic_image: Image.Image) -> bytes:
    buf = io.BytesIO()
    synthetic_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def synthetic_jpeg_bytes(synthetic_image: Image.Image) -> bytes:
    buf = io.BytesIO()
    synthetic_image.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@pytest.fixture(scope="session")
def shared_config(tmp_path_factory: pytest.TempPathFactory) -> EngineConfig:
    """Strict default-policy config (blocks UNCERTAIN inputs)."""
    out_dir = tmp_path_factory.mktemp("radilens_outputs")
    return EngineConfig(
        device_preference="cpu",
        outputs_dir=out_dir,
        cache_models=True,
        default_seed=42,
        lime_num_samples=25,
        shap_max_evals=16,
        shap_batch_size=8,
        allow_uncertain_inputs=False,
    )


@pytest.fixture(scope="session")
def research_config(tmp_path_factory: pytest.TempPathFactory) -> EngineConfig:
    """Server-side research-testing config explicitly permitting UNCERTAIN synthetic fixtures."""
    out_dir = tmp_path_factory.mktemp("radilens_research_outputs")
    return EngineConfig(
        device_preference="cpu",
        outputs_dir=out_dir,
        cache_models=True,
        default_seed=42,
        lime_num_samples=25,
        shap_max_evals=16,
        shap_batch_size=8,
        allow_uncertain_inputs=True,
    )


@pytest.fixture(scope="session")
def shared_registry(shared_config: EngineConfig) -> ModelRegistry:
    return ModelRegistry(config=shared_config)


@pytest.fixture(autouse=True)
def _isolate_tests_from_private_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent private .env credentials from leaking into isolated unit/integration tests."""
    for var in (
        "DATABASE_URL",
        "SUPABASE_URL",
        "SUPABASE_JWT_ISSUER",
        "SUPABASE_JWT_AUDIENCE",
        "SUPABASE_JWKS_URL",
        "SUPABASE_JWT_SECRET",
        "RADILENS_AUTH_MODE",
        "RADILENS_ENABLE_LOCAL_OPERATOR_MODE",
        "RADILENS_OPERATOR_TOKEN",
        "RADILENS_STORAGE_PROVIDER",
        "R2_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET_NAME",
        "R2_ENDPOINT_URL",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(scope="session")
def shared_segmenter(shared_config: EngineConfig) -> LungSegmenter:
    return LungSegmenter(config=shared_config)
