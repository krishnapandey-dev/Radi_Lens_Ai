"""Pretrained chest radiograph view and fail-closed content verification (INF-001)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from PIL import Image

from backend.config import EngineConfig, get_default_config
from backend.ml.security import sanitize_error_message
from backend.schemas import SuitabilityOutcome


XINARIO_WEIGHT_URL = (
    "https://github.com/mlmed/torchxrayvision/releases/download/v1/"
    "xinario_chestViewSplit_resnet-50.pt"
)
XINARIO_DEFAULT_WEIGHTS_PATH = (
    Path.home() / ".torchxrayvision" / "models_data" / "xinario_chestViewSplit_resnet-50.pt"
)
_IMAGENET_NORM = torchvision.transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
_XRV_CENTER_CROP = xrv.datasets.XRayCenterCrop()


class _LocalXinarioResNet50Wrapper(nn.Module):
    """Explicit local loader matching xrv.baseline_models.xinario.ViewModel preprocessing."""

    targets = ["Frontal", "Lateral"]

    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Verifier checkpoint not found at {weights_path}")
        self.backbone = torchvision.models.resnet.resnet50()
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(state)
        del state
        self.backbone.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.repeat(1, 3, 1, 1)
        x = (x + 1024.0) / 2048.0
        x = _IMAGENET_NORM(x)
        return self.backbone(x)[:, :2]


@dataclass(frozen=True)
class ContentVerificationOutput:
    """Thread-safe verification result carrying model provenance and uncalibrated scores."""

    outcome: SuitabilityOutcome
    reasons: list[str]
    verification_status: str
    model_version: str | None = None
    weight_source: str | None = None
    license_name: str | None = None
    scores: dict[str, float] | None = None


class TorchXRayVisionViewVerifier:
    """Lazy, thread-safe CPU verifier using Apache-2.0 TorchXRayVision xinario ViewModel.

    Capabilities and documented limits:
    - Trained specifically on chest radiographs to separate Frontal vs. Lateral views.
    - Deterministically rejects clear lateral chest views (and incompatible projections
      scoring above the configured lateral rejection ceiling).
    - Because a 2-class Frontal/Lateral model lacks a non-radiograph class, passing a
      non-lateral score does NOT prove chest-radiograph identity over non-chest X-rays or
      arbitrary grayscale photographs. Accordingly, automatic acceptance remains disabled
      by default (`verifier_allow_auto_accept=False`), failing conservatively to UNCERTAIN.
    """

    method_name = "torchxrayvision_xinario_resnet50_view_v1"
    model_version = "xinario_chestViewSplit_resnet-50.pt (TorchXRayVision ViewModel, ResNet-50)"
    weight_source = XINARIO_WEIGHT_URL
    license_name = "Apache-2.0"

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or get_default_config()
        self._load_lock = RLock()
        self._exec_lock = RLock()
        self._model: nn.Module | None = None
        self._loaded_weights_source: str | None = None

    def _resolve_weights_path(self, cfg: EngineConfig) -> Path:
        if cfg.verifier_weights_path is not None:
            return Path(cfg.verifier_weights_path)
        return XINARIO_DEFAULT_WEIGHTS_PATH

    def _get_or_load_model(self, cfg: EngineConfig) -> tuple[nn.Module, str]:
        with self._load_lock:
            if self._model is not None:
                return self._model, self._loaded_weights_source or self.weight_source

            weights_path = self._resolve_weights_path(cfg)
            if cfg.verifier_weights_path is not None:
                model = _LocalXinarioResNet50Wrapper(weights_path)
                source = f"{weights_path.name} (local weights_only=True)"
            else:
                if not weights_path.is_file() and not cfg.verifier_allow_weight_download:
                    raise FileNotFoundError(
                        f"Pretrained verifier weights missing at {weights_path} and download disabled."
                    )
                model = xrv.baseline_models.xinario.ViewModel()
                source = f"{self.weight_source} [cached: {weights_path.name}]"

            model = model.to(torch.device("cpu")).eval()
            self._model = model
            self._loaded_weights_source = source
            return self._model, source

    @staticmethod
    def _preprocess(image: Image.Image) -> torch.Tensor:
        """Apply TorchXRayVision grayscale [-1024, 1024] normalization, center-crop, and 224x224 resize."""
        gray_img = image if image.mode == "L" else image.convert("L")
        gray_u8 = np.asarray(gray_img, dtype=np.uint8)
        normalized = xrv.datasets.normalize(gray_u8.astype(np.float32), 255)[None, :, :]
        cropped = _XRV_CENTER_CROP(normalized)
        tensor = torch.from_numpy(np.ascontiguousarray(cropped)).unsqueeze(0).float()
        if tensor.shape[2:] != (224, 224):
            tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
        return tensor

    def verify_detailed(
        self,
        image: Image.Image,
        config: EngineConfig | None = None,
    ) -> ContentVerificationOutput:
        """Run fail-closed pretrained view verification on a quality-passing image."""
        cfg = config or self.config
        try:
            model, provenance = self._get_or_load_model(cfg)
            tensor = self._preprocess(image).to(torch.device("cpu"))
            with self._exec_lock:
                with torch.inference_mode():
                    logits = model(tensor)[0]
                    probs = torch.softmax(logits, dim=0)
                    frontal_score = round(float(probs[0].item()), 6)
                    lateral_score = round(float(probs[1].item()), 6)
                    frontal_logit = round(float(logits[0].item()), 4)
                    lateral_logit = round(float(logits[1].item()), 4)
        except Exception as exc:
            err_msg = sanitize_error_message(exc, "radiograph_content_verifier")
            return ContentVerificationOutput(
                outcome=SuitabilityOutcome.UNCERTAIN,
                reasons=[
                    f"Pretrained radiograph view verifier unavailable ({err_msg}); failing closed as UNCERTAIN."
                ],
                verification_status="VERIFIER_UNAVAILABLE_FAIL_CLOSED",
                model_version=self.model_version,
                weight_source=self._loaded_weights_source or self.weight_source,
                license_name=self.license_name,
                scores=None,
            )

        scores = {
            "uncalibrated_frontal_score": frontal_score,
            "uncalibrated_lateral_score": lateral_score,
            "raw_frontal_logit": frontal_logit,
            "raw_lateral_logit": lateral_logit,
        }

        if lateral_score >= cfg.verifier_lateral_rejection_threshold:
            return ContentVerificationOutput(
                outcome=SuitabilityOutcome.REJECTED,
                reasons=[
                    (
                        f"Pretrained view classifier ({self.model_version}) produced high non-frontal / "
                        f"lateral-view score ({lateral_score:.4f} >= threshold "
                        f"{cfg.verifier_lateral_rejection_threshold:.2f}); unsupported lateral view or "
                        "incompatible grayscale projection rejected."
                    )
                ],
                verification_status="REJECTED_NON_FRONTAL_OR_LATERAL_VIEW",
                model_version=self.model_version,
                weight_source=provenance,
                license_name=self.license_name,
                scores=scores,
            )

        if (
            cfg.verifier_allow_auto_accept
            and frontal_score >= cfg.verifier_frontal_acceptance_threshold
        ):
            return ContentVerificationOutput(
                outcome=SuitabilityOutcome.ACCEPTED,
                reasons=[
                    (
                        f"Pretrained view classifier indicated frontal-consistent projection "
                        f"(uncalibrated_frontal_score={frontal_score:.4f} >= "
                        f"{cfg.verifier_frontal_acceptance_threshold:.2f}) with server-enabled "
                        "automatic acceptance."
                    )
                ],
                verification_status="FRONTAL_VIEW_ACCEPTED_SERVER_CONFIGURED",
                model_version=self.model_version,
                weight_source=provenance,
                license_name=self.license_name,
                scores=scores,
            )

        reason = (
            f"Pretrained view classifier ({self.model_version}) did not flag lateral view "
            f"(uncalibrated scores: frontal={frontal_score:.4f}, lateral={lateral_score:.4f}), "
            "but this binary Frontal/Lateral model cannot distinguish frontal chest X-rays from "
            "non-chest radiographs or unrelated grayscale photographs."
        )
        if not cfg.verifier_allow_auto_accept:
            status = "VIEW_CHECK_FRONTAL_CONSISTENT_IDENTITY_UNVERIFIED"
            reasons = [
                reason,
                "Automatic suitability acceptance is disabled (verifier_allow_auto_accept=False); conservative UNCERTAIN gating retained.",
            ]
        else:
            status = "FRONTAL_SCORE_BELOW_ACCEPTANCE_THRESHOLD"
            reasons = [
                reason,
                (
                    f"Uncalibrated frontal score ({frontal_score:.4f}) is below configured "
                    f"acceptance threshold ({cfg.verifier_frontal_acceptance_threshold:.2f})."
                ),
            ]

        return ContentVerificationOutput(
            outcome=SuitabilityOutcome.UNCERTAIN,
            reasons=reasons,
            verification_status=status,
            model_version=self.model_version,
            weight_source=provenance,
            license_name=self.license_name,
            scores=scores,
        )

    def verify(self, image: Image.Image) -> tuple[SuitabilityOutcome, list[str], str]:
        """RadiographContentVerifier Protocol adapter returning (outcome, reasons, status)."""
        out = self.verify_detailed(image, config=self.config)
        return out.outcome, out.reasons, out.verification_status
