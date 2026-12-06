"""Manifest-driven controlled public evaluation script with integrity checks and exit codes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EngineConfig
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.security import sanitize_error_message
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique


DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "public_eval" / "manifest.json"


class ManifestImageEntry(BaseModel):
    """Validated public evaluation sample entry."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    sha256: str
    reference_label: Literal["NORMAL", "PNEUMONIA"] | None = None
    view_type: Literal["frontal", "lateral", "unknown"] = "unknown"
    potential_training_overlap: str
    mode: AnalysisMode | None = None
    explanations: list[XAITechnique] | None = None
    run_segmentation: bool | None = None
    save_artifacts: bool | None = None
    compute_attribution_proxy: bool | None = None
    notes: str | None = None

    @field_validator("relative_path")
    @classmethod
    def _validate_relative_path(cls, v: str) -> str:
        clean = v.strip()
        p = Path(clean)
        if not clean or p.is_absolute() or ".." in p.parts:
            raise ValueError(f"relative_path must be a safe relative path, got '{v}'.")
        return clean

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, v: str) -> str:
        norm = v.strip().lower()
        if len(norm) != 64 or any(c not in "0123456789abcdef" for c in norm):
            raise ValueError(f"sha256 must be a 64-character hex digest, got '{v}'.")
        return norm

    @field_validator("potential_training_overlap")
    @classmethod
    def _validate_overlap(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("potential_training_overlap disclosure must be non-empty.")
        return clean


class PublicEvalManifest(BaseModel):
    """Strict manifest schema defining dataset provenance, settings, and image cohort."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    source: str
    license: str
    notes: str = ""
    expected_models: list[ModelId] = Field(
        default_factory=lambda: [
            ModelId.RESNET18,
            ModelId.DENSENET121,
            ModelId.VGG16,
            ModelId.DAVIT_TINY,
        ]
    )
    default_mode: AnalysisMode = AnalysisMode.COMPARATIVE
    default_explanations: list[XAITechnique] = Field(
        default_factory=lambda: [XAITechnique.GRADCAM]
    )
    default_run_segmentation: bool = True
    default_save_artifacts: bool = True
    default_compute_attribution_proxy: bool = True
    allow_uncertain_inputs: bool = True
    images: list[ManifestImageEntry]

    @field_validator("dataset_name", "source", "license")
    @classmethod
    def _validate_non_empty_text(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Manifest metadata field cannot be empty.")
        return clean

    @field_validator("expected_models")
    @classmethod
    def _validate_models(cls, v: list[ModelId]) -> list[ModelId]:
        if not v or len(set(v)) != len(v):
            raise ValueError("expected_models must be non-empty and duplicate-free.")
        return v

    @field_validator("images")
    @classmethod
    def _validate_images(cls, v: list[ManifestImageEntry]) -> list[ManifestImageEntry]:
        if not v:
            raise ValueError("Manifest must contain at least one image entry.")
        return v


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def validate_manifest_and_files(
    manifest_path: Path,
) -> tuple[PublicEvalManifest | None, list[Path], list[str]]:
    """Load and validate manifest schema, relative paths, file existence, and SHA-256 digests."""
    if not manifest_path.is_file():
        return None, [], [f"Manifest file not found: {manifest_path}"]

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text)
        manifest = PublicEvalManifest.model_validate(raw_obj)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        return None, [], [f"Invalid manifest ({manifest_path.name}): {exc}"]

    base_dir = manifest_path.resolve().parent
    resolved_paths: list[Path] = []
    errors: list[str] = []
    seen_paths: set[Path] = set()
    seen_hashes: set[str] = set()

    for entry in manifest.images:
        candidate = (base_dir / entry.relative_path).resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError:
            errors.append(f"Unsafe path escapes manifest directory: {entry.relative_path}")
            continue

        if not candidate.is_file():
            errors.append(f"Missing evaluation image: {entry.relative_path}")
            continue

        if candidate in seen_paths or entry.sha256 in seen_hashes:
            errors.append(f"Duplicate evaluation image: {entry.relative_path}")
            continue
        seen_paths.add(candidate)
        seen_hashes.add(entry.sha256)
        try:
            actual_sha = _sha256_file(candidate)
        except OSError as exc:
            errors.append(sanitize_error_message(exc, "evaluation_image_read"))
            continue
        if actual_sha != entry.sha256:
            errors.append(
                f"Checksum mismatch for {entry.relative_path}: expected {entry.sha256}, got {actual_sha}"
            )
            continue

        resolved_paths.append(candidate)

    if errors:
        return None, [], errors
    return manifest, resolved_paths, []


def _artifact_exists(uri: str | None, cfg: EngineConfig) -> bool:
    if not uri:
        return False
    try:
        output_root = Path(cfg.outputs_dir).resolve()
        if uri.startswith("local://outputs/"):
            path = output_root / uri[len("local://outputs/"):]
        elif uri.startswith("local://"):
            path = PROJECT_ROOT / uri[len("local://"):]
        else:
            path = Path(uri)
        path = path.resolve()
        path.relative_to(output_root)
        return path.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


def run_public_evaluation(
    manifest_path: Path,
    pipeline: RadiLensPipeline | None = None,
    output_path: Path | None = None,
    *,
    reviewed_inputs: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Validate manifest, run configured pipeline evaluations, and return (exit_code, report)."""
    manifest, image_paths, validation_errors = validate_manifest_and_files(manifest_path)
    if manifest is None:
        report = {
            "status": "invalid_manifest_or_dataset",
            "exit_code": 2,
            "manifest_path": str(manifest_path),
            "errors": validation_errors,
            "limitations": [
                "Evaluation aborted prior to inference because manifest validation or image integrity verification failed."
            ],
        }
        return 2, report

    max_combo = max(
        len(manifest.expected_models) * len(entry.explanations if entry.explanations is not None else manifest.default_explanations)
        for entry in manifest.images
    )
    try:
        cfg = (
            pipeline.config
            if pipeline is not None
            else EngineConfig(
                device_preference="cpu",
                cache_models=True,
                max_cached_models=4,
                allow_uncertain_inputs=manifest.allow_uncertain_inputs and reviewed_inputs is True,
                max_explanation_combinations=max(4, min(16, max_combo)),
                max_estimated_xai_workload_units=5000,
                lime_num_samples=60,
                shap_max_evals=32,
                shap_batch_size=8,
            )
        )
    except ValueError as exc:
        report = {
            "status": "invalid_configuration",
            "exit_code": 2,
            "manifest_path": str(manifest_path),
            "errors": [f"Invalid evaluation EngineConfig: {exc}"],
        }
        return 2, report

    active_pipeline = pipeline or RadiLensPipeline(config=cfg)

    expected_images = len(manifest.images)
    processed_images = 0
    successful_analyses = 0
    failed_analyses = 0
    skipped_analyses = 0
    expected_model_xai_combinations = 0
    completed_model_xai_combinations = 0
    failed_model_xai_combinations = 0
    missing_or_failed_artifacts: list[str] = []
    image_reports: list[dict[str, Any]] = []
    missing_or_failed_operations: list[str] = []
    prepared = []

    for entry_cfg, img_path in zip(manifest.images, image_paths):
        eff_mode = entry_cfg.mode or manifest.default_mode
        eff_exps = (
            entry_cfg.explanations if entry_cfg.explanations is not None else manifest.default_explanations
        )
        eff_models = (
            [manifest.expected_models[0]]
            if eff_mode in (AnalysisMode.QUICK, AnalysisMode.DETAILED)
            else list(manifest.expected_models)
        )
        eff_run_seg = (
            entry_cfg.run_segmentation
            if entry_cfg.run_segmentation is not None
            else manifest.default_run_segmentation
        )
        eff_save_artifacts = (
            entry_cfg.save_artifacts
            if entry_cfg.save_artifacts is not None
            else manifest.default_save_artifacts
        )
        eff_proxy = (
            entry_cfg.compute_attribution_proxy
            if entry_cfg.compute_attribution_proxy is not None
            else manifest.default_compute_attribution_proxy
        )

        img_expected_combos = len(eff_models) * len(eff_exps)
        expected_model_xai_combinations += img_expected_combos

        try:
            req = AnalysisRequest(
                mode=eff_mode,
                primary_model_id=eff_models[0],
                model_ids=eff_models if eff_mode == AnalysisMode.COMPARATIVE else None,
                explanations=eff_exps,
                run_segmentation=eff_run_seg,
                save_artifacts=eff_save_artifacts,
                compute_attribution_proxy=eff_proxy,
                attribution_proxy_threshold=0.5,
                is_synthetic_test_input=False,
            )
        except ValidationError as exc:
            report = {
                "status": "invalid_configuration",
                "exit_code": 2,
                "manifest_path": str(manifest_path),
                "errors": [f"Invalid request config for {entry_cfg.relative_path}: {exc}"],
            }
            return 2, report

        if eff_proxy and (not eff_run_seg or not eff_exps):
            return 2, {"status": "invalid_configuration", "exit_code": 2,
                       "errors": [f"Attribution proxy requires segmentation and XAI: {entry_cfg.relative_path}"]}
        prepared.append((entry_cfg, img_path, req, eff_models, eff_exps, eff_save_artifacts, img_expected_combos))

    for entry_cfg, img_path, req, eff_models, eff_exps, eff_save_artifacts, img_expected_combos in prepared:
        processed_images += 1
        try:
            resp = active_pipeline.analyze(img_path, request=req, trusted_reviewed_input=reviewed_inputs)
        except Exception as exc:
            failed_analyses += 1
            failed_model_xai_combinations += img_expected_combos
            missing_or_failed_operations.append(f"{entry_cfg.relative_path}:analysis_exception")
            image_reports.append({"relative_path": entry_cfg.relative_path, "status": "failed",
                                  "errors": [sanitize_error_message(exc, "public_evaluation")],
                                  "expected_model_xai_combinations": img_expected_combos,
                                  "completed_model_xai_combinations": 0,
                                  "failed_model_xai_combinations": img_expected_combos})
            continue

        image_missing = []
        if req.run_segmentation and (resp.segmentation is None or resp.segmentation.status != "success"):
            image_missing.append("segmentation")
        if req.compute_attribution_proxy and (
            resp.severity is None or resp.severity.attribution_proxy is None
            or "attribution_proxy" not in resp.operations_summary.get("executed", [])
        ):
            image_missing.append("attribution_proxy")
        missing_or_failed_operations.extend(f"{entry_cfg.relative_path}:{op}" for op in image_missing)
        artifacts_before = len(missing_or_failed_artifacts)

        exp_by_pair = {(e.model_id, e.technique): e for e in resp.explanations}
        img_completed_combos = 0
        img_failed_combos = 0
        for m in eff_models:
            for tech in eff_exps:
                exp = exp_by_pair.get((m.value, tech))
                if exp is not None and exp.status == "success":
                    img_completed_combos += 1
                    completed_model_xai_combinations += 1
                    if eff_save_artifacts:
                        if "artifact_save_error" in exp.configuration:
                            missing_or_failed_artifacts.append(
                                f"{entry_cfg.relative_path}:{m.value}:{tech.value}:artifact_save_error"
                            )
                        required_paths = [exp.heatmap_path, exp.overlay_path, exp.raw_artifact_path]
                        if exp.attribution_type == "signed_contribution":
                            required_paths.extend([exp.positive_map_path, exp.negative_map_path])
                        if any(not _artifact_exists(p, cfg) for p in required_paths):
                            missing_or_failed_artifacts.append(
                                f"{entry_cfg.relative_path}:{m.value}:{tech.value}:missing_file"
                            )
                else:
                    img_failed_combos += 1
                    failed_model_xai_combinations += 1

        all_preds_ok = all(
            (m.value in resp.predictions and resp.predictions[m.value].status == "success")
            for m in eff_models
        )
        image_ok = (
            resp.status == "success"
            and all_preds_ok
            and img_completed_combos == img_expected_combos
            and not image_missing
            and len(missing_or_failed_artifacts) == artifacts_before
        )
        if image_ok:
            successful_analyses += 1
        else:
            failed_analyses += 1

        image_reports.append(
            {
                "relative_path": entry_cfg.relative_path,
                "sha256": entry_cfg.sha256,
                "reference_label": entry_cfg.reference_label,
                "view_type": entry_cfg.view_type,
                "potential_training_overlap": entry_cfg.potential_training_overlap,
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
                        "mean_abs_score": e.mean_abs_score,
                        "surrogate_fidelity": e.surrogate_fidelity,
                        "quality_metrics": e.quality_metrics,
                        "overlay_exists": _artifact_exists(e.overlay_path, cfg),
                        "raw_npz_exists": _artifact_exists(e.raw_artifact_path, cfg),
                    }
                    for e in resp.explanations
                ],
                "severity": resp.severity.model_dump() if resp.severity else None,
                "expected_model_xai_combinations": img_expected_combos,
                "completed_model_xai_combinations": img_completed_combos,
                "failed_model_xai_combinations": img_failed_combos,
                "total_latency_ms": resp.total_latency_ms,
                "errors": resp.errors,
                "warnings": resp.warnings,
                "missing_or_failed_operations": image_missing,
            }
        )

    skipped_analyses = expected_images - processed_images
    has_failures = (
        failed_analyses > 0
        or skipped_analyses > 0
        or completed_model_xai_combinations < expected_model_xai_combinations
        or len(missing_or_failed_artifacts) > 0
        or bool(missing_or_failed_operations)
    )
    exit_code = 1 if has_failures else 0
    overall_status = "failed_or_partial" if has_failures else "success"

    report = {
        "status": overall_status,
        "exit_code": exit_code,
        "manifest": {
            "dataset_name": manifest.dataset_name,
            "source": manifest.source,
            "license": manifest.license,
            "notes": manifest.notes,
            "allow_uncertain_inputs": manifest.allow_uncertain_inputs,
        },
        "summary": {
            "expected_images": expected_images,
            "processed_images": processed_images,
            "successful_analyses": successful_analyses,
            "failed_analyses": failed_analyses,
            "skipped_analyses": skipped_analyses,
            "expected_model_xai_combinations": expected_model_xai_combinations,
            "completed_model_xai_combinations": completed_model_xai_combinations,
            "failed_model_xai_combinations": failed_model_xai_combinations,
            "missing_or_failed_artifacts": missing_or_failed_artifacts,
            "missing_or_failed_operations": missing_or_failed_operations,
        },
        "limitations": [
            "Convenience evaluation sample only; sample size and class balance cannot establish clinical accuracy or population generalization.",
            "Public images carry disclosed potential training-data overlap unless proven from a held-out split.",
            "No reference ground-truth lung segmentation masks are included in the public manifest (Dice/IoU unavailable).",
            "Softmax probabilities and unverified research outputs must not be interpreted clinically.",
        ],
        "images": image_reports,
    }

    target_out = output_path or (cfg.outputs_dir / "public_eval" / "public_cxr_eval_results.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return exit_code, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run manifest-validated RadiLens V2 public sample evaluation.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the JSON evaluation manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    parser.add_argument("--confirm-reviewed-frontal-cohort", action="store_true", help="Trusted operator reviewed all inputs as frontal CXRs for research.")
    args = parser.parse_args(argv)
    exit_code, report = run_public_evaluation(manifest_path=args.manifest, output_path=args.output, reviewed_inputs=args.confirm_reviewed_frontal_cohort)
    print(json.dumps(report, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
