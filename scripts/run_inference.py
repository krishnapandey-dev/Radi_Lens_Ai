"""CLI entrypoint for running RadiLens V2 inference on an image file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RadiLens V2 inference pipeline.")
    parser.add_argument("--image", required=True, help="Path to JPEG or PNG chest X-ray image.")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in AnalysisMode],
        default=AnalysisMode.QUICK.value,
        help="Execution mode (quick, detailed, comparative).",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        choices=[m.value for m in ModelId],
        default=None,
        help="Optional model IDs (resnet18, densenet121, vgg16, davit_tiny).",
    )
    parser.add_argument(
        "--primary-model",
        choices=[m.value for m in ModelId],
        default=ModelId.RESNET18.value,
        help="Primary model ID for quick/detailed modes when --models is omitted.",
    )
    parser.add_argument(
        "--xai",
        nargs="*",
        choices=[t.value for t in XAITechnique],
        default=[],
        help="XAI techniques to compute on demand.",
    )
    parser.add_argument("--no-seg", action="store_true", help="Skip lung segmentation stage.")
    parser.add_argument("--lung-focused", action="store_true", help="Classify lung-masked image.")
    parser.add_argument("--no-save", action="store_true", help="Do not write PNG outputs.")
    parser.add_argument("--synthetic", action="store_true", help="Mark input as synthetic test image.")
    parser.add_argument(
        "--confirm-reviewed-frontal",
        action="store_true",
        help="Trusted local operator confirms this exact image is a frontal chest radiograph (research only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.confirm_reviewed_frontal and not args.synthetic:
        print("Review the image first, then use --confirm-reviewed-frontal. Research use only.", file=sys.stderr)
        return 2
    cfg = EngineConfig(allow_uncertain_inputs=True)
    request = AnalysisRequest(
        mode=AnalysisMode(args.mode),
        model_ids=[ModelId(m) for m in args.models] if args.models else None,
        primary_model_id=ModelId(args.primary_model),
        explanations=[XAITechnique(t) for t in args.xai],
        run_segmentation=not args.no_seg,
        use_lung_focused_input=args.lung_focused,
        save_artifacts=not args.no_save,
        is_synthetic_test_input=args.synthetic,
    )
    pipeline = RadiLensPipeline(config=cfg)
    response = pipeline.analyze(Path(args.image), request=request, trusted_reviewed_input=True)
    print(response.model_dump_json(indent=2))
    return 0 if response.status in ("success", "partial_success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
