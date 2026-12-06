"""Controlled research evaluation on de-identified public chest X-ray samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique


def main() -> int:
    eval_dir = PROJECT_ROOT / "data" / "public_eval"
    if not eval_dir.is_dir():
        print(json.dumps({"status": "skipped", "reason": "data/public_eval not found"}))
        return 0

    images = sorted(
        p for p in eval_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images:
        print(json.dumps({"status": "skipped", "reason": "No evaluation images found"}))
        return 0

    # Explicit server-side research configuration permitting UNCERTAIN inputs
    cfg = EngineConfig(
        device_preference="cpu",
        cache_models=True,
        max_cached_models=4,
        allow_uncertain_inputs=True,
        max_explanation_combinations=16,
        max_estimated_xai_workload_units=5000,
        lime_num_samples=60,
        shap_max_evals=32,
        shap_batch_size=8,
    )
    pipeline = RadiLensPipeline(config=cfg)

    results: list[dict] = []
    for idx, img_path in enumerate(images):
        # Run all 4 XAI techniques on first two images (normal/NIH + pneumonia/high-res),
        # and comparative + gradcam on the remaining two to keep CPU runtime bounded.
        xai_list = (
            [XAITechnique.GRADCAM, XAITechnique.GRADCAM_PLUS, XAITechnique.LIME, XAITechnique.SHAP]
            if img_path.name in {"00000001_000.png", "covid-19-pneumonia-58-prior.jpg"}
            else [XAITechnique.GRADCAM]
        )
        req = AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            explanations=xai_list,
            run_segmentation=True,
            save_artifacts=True,
            compute_attribution_proxy=True,
            attribution_proxy_threshold=0.5,
            is_synthetic_test_input=False,
        )
        resp = pipeline.analyze(img_path, request=req)
        results.append({
            "filename": img_path.name,
            "status": resp.status,
            "unvalidated_research_output": resp.unvalidated_research_output,
            "validation": resp.validation.model_dump(),
            "suitability": resp.suitability.model_dump() if resp.suitability else None,
            "segmentation": resp.segmentation.model_dump() if resp.segmentation else None,
            "predictions": {
                k: {
                    "predicted_class": v.predicted_class,
                    "pneumonia_probability": v.pneumonia_probability,
                    "normal_probability": v.normal_probability,
                    "applied_threshold": v.applied_threshold,
                    "status": v.status,
                }
                for k, v in resp.predictions.items()
            },
            "comparison": resp.comparison.model_dump() if resp.comparison else None,
            "explanations": [
                {
                    "model_id": e.model_id,
                    "technique": e.technique.value,
                    "status": e.status,
                    "attribution_type": e.attribution_type,
                    "min_score": e.min_score,
                    "max_score": e.max_score,
                    "surrogate_fidelity": e.surrogate_fidelity,
                    "quality_metrics": e.quality_metrics,
                    "overlay_exists": bool(e.overlay_path and Path(e.overlay_path).is_file()),
                    "positive_map_exists": bool(e.positive_map_path and Path(e.positive_map_path).is_file()),
                    "negative_map_exists": bool(e.negative_map_path and Path(e.negative_map_path).is_file()),
                    "raw_npz_exists": bool(e.raw_artifact_path and Path(e.raw_artifact_path).is_file()),
                }
                for e in resp.explanations
            ],
            "severity": resp.severity.model_dump() if resp.severity else None,
            "total_latency_ms": resp.total_latency_ms,
            "errors": resp.errors,
            "warnings": resp.warnings,
        })

    out_dir = cfg.outputs_dir / "public_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "public_cxr_eval_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
