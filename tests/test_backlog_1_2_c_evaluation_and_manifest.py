"""Phase 1.2.C focused deterministic tests for SCI-007 (evaluation fidelity/stability) and SCI-008 (manifest evaluation)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from backend.config import EngineConfig
from backend.ml.explainability import finalize_explanation
from backend.ml.explainability.evaluation import (
    compare_spatial_attributions,
    evaluate_deletion_curve,
    evaluate_perturbation_sensitivity,
)
from backend.ml.registry import DEFAULT_REGISTRATIONS, LoadedModelEntry
from backend.schemas import (
    AnalysisMode,
    AnalysisResponse,
    CheckpointMetadata,
    ExplanationResult,
    ModelId,
    ModelPrediction,
    SegmentationResult,
    SuitabilityOutcome,
    SuitabilityResult,
    ValidationResult,
    XAITechnique,
)
from scripts.evaluate_public_sample import main as eval_cli_main
from scripts.evaluate_public_sample import run_public_evaluation, validate_manifest_and_files


class _TopLeftSensitiveModel(nn.Module):
    """Lightweight differentiable mock classifier sensitive strongly to top-left quadrant intensity."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # High positive weight on top-left (0:64, 0:64)
        tl_mean = x[:, :, :64, :64].mean(dim=(1, 2, 3))
        logit_pos = tl_mean * 3.0
        logit_neg = torch.zeros_like(logit_pos)
        return torch.stack([logit_neg, logit_pos], dim=1)


def _make_stub_entry(model_id: str = "resnet18") -> LoadedModelEntry:
    reg = DEFAULT_REGISTRATIONS[model_id]
    meta = CheckpointMetadata(
        model_id=model_id,
        checkpoint_path=f"models/{reg.checkpoint_filename}",
        file_size_bytes=128,
        sha256=reg.expected_sha256,
        weights_only_loaded=True,
        state_dict_format="mock",
        class_names=["NORMAL", "PNEUMONIA"],
        class_to_index={"NORMAL": 0, "PNEUMONIA": 1},
        input_size=224,
        threshold=0.5,
        threshold_source="provisional_default",
        weight_dtypes=["float32"],
        parameter_count=0,
        tensor_count=0,
        all_tensors_finite=True,
    )
    return LoadedModelEntry(
        registration=reg,
        metadata=meta,
        model=_TopLeftSensitiveModel().eval(),
        device=torch.device("cpu"),
    )


# ---------------------------------------------------------------------------
# SCI-007: Spatial attribution comparison, sensitivity, and seeded deletion
# ---------------------------------------------------------------------------


def test_sci007_identical_and_spatially_distinct_equal_magnitude_maps() -> None:
    map_a = np.zeros((224, 224), dtype=np.float32)
    map_a[10:50, 10:50] = 0.8
    map_a[60:80, 60:80] = -0.4

    # Identical maps -> cosine=1.0, normalized_abs_diff=0.0
    same = compare_spatial_attributions(map_a, map_a)
    assert same["cosine_similarity"] == 1.0
    assert same["normalized_abs_diff"] == 0.0
    assert same["mean_abs_difference"] == 0.0
    assert same["degenerate_reason"] is None

    # Disjoint spatial support with IDENTICAL mean_abs_score
    map_disjoint = np.zeros((224, 224), dtype=np.float32)
    map_disjoint[160:200, 160:200] = 0.8
    map_disjoint[120:140, 120:140] = -0.4
    assert float(np.mean(np.abs(map_a))) == pytest.approx(float(np.mean(np.abs(map_disjoint))))

    diff = compare_spatial_attributions(map_a, map_disjoint)
    assert diff["cosine_similarity"] == 0.0
    assert diff["normalized_abs_diff"] == 1.0

    # Opposite signs -> cosine=-1.0, normalized_abs_diff=1.0
    opp = compare_spatial_attributions(map_a, -map_a)
    assert opp["cosine_similarity"] == -1.0
    assert opp["normalized_abs_diff"] == 1.0


def test_sci007_invalid_and_degenerate_attribution_maps_handled() -> None:
    zeros = np.zeros((224, 224), dtype=np.float32)
    ones = np.ones((224, 224), dtype=np.float32)
    const = np.full((224, 224), 0.5, dtype=np.float32)

    zz = compare_spatial_attributions(zeros, zeros)
    assert zz["cosine_similarity"] == 1.0
    assert zz["normalized_abs_diff"] == 0.0
    assert zz["degenerate_reason"] == "both_zero"

    zn = compare_spatial_attributions(zeros, ones)
    assert zn["cosine_similarity"] == 0.0
    assert zn["normalized_abs_diff"] == 1.0
    assert zn["degenerate_reason"] == "one_zero"

    cc = compare_spatial_attributions(const, const)
    assert cc["cosine_similarity"] == 1.0
    assert cc["is_constant_a"] is True
    assert cc["degenerate_reason"] == "constant_map"

    # Non-finite, 3D, empty, and mismatched dimensions rejected cleanly
    bad = zeros.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compare_spatial_attributions(bad, zeros)
    with pytest.raises(ValueError, match="Incompatible"):
        compare_spatial_attributions(np.zeros((10, 10), dtype=np.float32), np.zeros((12, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="Incompatible"):
        compare_spatial_attributions(np.zeros((224, 224, 1), dtype=np.float32), zeros)


def test_sci007_in_memory_sensitivity_and_seeded_deletion_reproducibility(
    tmp_path: Path,
) -> None:
    entry = _make_stub_entry("resnet18")
    cfg = EngineConfig(outputs_dir=tmp_path / "outputs")

    # Image with bright top-left activation quadrant
    rgb_224 = np.full((224, 224, 3), 0.2, dtype=np.float32)
    rgb_224[:64, :64, :] = 0.9
    orig_img = Image.fromarray((rgb_224 * 255).astype(np.uint8), mode="RGB")

    # 1. Perturbation sensitivity captures in-memory raw maps without saving NPZ artifacts
    def _explain_in_memory(arr: np.ndarray) -> ExplanationResult:
        # Purely spatial response proportional to input luminance pattern in classifier frame
        raw_map = (arr.mean(axis=2) - 0.5).astype(np.float32)
        return finalize_explanation(
            model_id="resnet18",
            technique=XAITechnique.LIME,
            target_class_name="PNEUMONIA",
            target_class_index=1,
            raw_map=raw_map,
            original_image=orig_img,
            execution_time_ms=1.0,
            configuration={},
            attribution_type="signed_contribution",
            save_artifacts=False,
            config=cfg,
        )

    sens_1 = evaluate_perturbation_sensitivity(rgb_224, _explain_in_memory, noise_std=0.03, seed=123)
    sens_2 = evaluate_perturbation_sensitivity(rgb_224, _explain_in_memory, noise_std=0.03, seed=123)
    assert sens_1["status"] == "success"
    assert sens_1 == sens_2
    assert 0.90 < sens_1["cosine_similarity"] <= 1.0
    assert 0.0 <= sens_1["normalized_abs_diff"] < 0.2
    assert not (tmp_path / "outputs" / "xai").exists()

    # Sensitivity also detects spatially shifted map even if mean_abs stays equal
    call_counter = {"n": 0}
    map_left = np.zeros((224, 224), dtype=np.float32)
    map_left[:40, :40] = 0.8
    map_right = np.zeros((224, 224), dtype=np.float32)
    map_right[180:220, 180:220] = 0.8

    def _shifted_explainer(_arr: np.ndarray) -> ExplanationResult:
        call_counter["n"] += 1
        m = map_left if call_counter["n"] == 1 else map_right
        return finalize_explanation(
            model_id="resnet18",
            technique=XAITechnique.GRADCAM,
            target_class_name="PNEUMONIA",
            target_class_index=1,
            raw_map=m,
            original_image=orig_img,
            execution_time_ms=1.0,
            configuration={},
            save_artifacts=False,
            config=cfg,
        )

    shifted = evaluate_perturbation_sensitivity(rgb_224, _shifted_explainer, seed=7)
    assert shifted["status"] == "success"
    assert shifted["mean_abs_delta"] == 0.0
    assert shifted["cosine_similarity"] == 0.0
    assert shifted["normalized_abs_diff"] == 1.0

    # 2. Seeded deletion curve vs random baseline reproducibility & sensitivity ordering
    attr_map = np.zeros((224, 224), dtype=np.float32)
    attr_map[:64, :64] = 1.0  # matches _TopLeftSensitiveModel sensitive region

    del_1 = evaluate_deletion_curve(entry, rgb_224, attr_map, target_class_index=1, steps=4, seed=99)
    del_2 = evaluate_deletion_curve(entry, rgb_224, attr_map, target_class_index=1, steps=4, seed=99)
    assert del_1 == del_2
    assert len(del_1["target_probabilities"]) == 4
    assert len(del_1["random_baseline_probabilities"]) == 4
    # Deleting top-left pixels drops target probability faster than random deletion
    assert del_1["auc_delta_vs_random"] > 0.0
    assert del_1["probability_drop"] > del_1["random_baseline_probability_drop"]


# ---------------------------------------------------------------------------
# SCI-008: Manifest validation, exit codes, and mock end-to-end summary
# ---------------------------------------------------------------------------


def _write_test_png(path: Path, val: int = 120) -> str:
    arr = np.full((64, 64, 3), val, dtype=np.uint8)
    arr[16:48, 16:48] = 60
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sci008_missing_and_invalid_manifests_return_exit_code_2(tmp_path: Path) -> None:
    # 1. Missing manifest -> exit code 2
    missing = tmp_path / "does_not_exist.json"
    assert eval_cli_main(["--manifest", str(missing)]) == 2

    # 2. Corrupted JSON -> exit code 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert eval_cli_main(["--manifest", str(bad_json)]) == 2

    # 3. Checksum mismatch -> exit code 2
    img_path = tmp_path / "sample.png"
    real_sha = _write_test_png(img_path)
    manifest_bad_sha = tmp_path / "manifest_bad_sha.json"
    manifest_bad_sha.write_text(
        json.dumps(
            {
                "dataset_name": "unit_test",
                "source": "unit",
                "license": "CC0",
                "expected_models": ["resnet18"],
                "images": [
                    {
                        "relative_path": "sample.png",
                        "sha256": "0" * 64,
                        "potential_training_overlap": "none (synthetic)",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m, paths, errs = validate_manifest_and_files(manifest_bad_sha)
    assert m is None and paths == []
    assert any("Checksum mismatch" in e for e in errs)
    assert eval_cli_main(["--manifest", str(manifest_bad_sha)]) == 2

    # 4. Path traversal -> exit code 2
    manifest_esc = tmp_path / "manifest_escape.json"
    manifest_esc.write_text(
        json.dumps(
            {
                "dataset_name": "unit_test",
                "source": "unit",
                "license": "CC0",
                "expected_models": ["resnet18"],
                "images": [
                    {
                        "relative_path": "../sample.png",
                        "sha256": real_sha,
                        "potential_training_overlap": "none",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert eval_cli_main(["--manifest", str(manifest_esc)]) == 2


class _MockEvalPipeline:
    """Lightweight mock RadiLensPipeline supporting configurable success/failure and artifact creation."""

    def __init__(self, cfg: EngineConfig, *, fail_on_filename: str | None = None, drop_artifact: bool = False) -> None:
        self.config = cfg
        self.fail_on_filename = fail_on_filename
        self.drop_artifact = drop_artifact

    def analyze(self, image_source: Path, request=None, *, trusted_reviewed_input=False) -> AnalysisResponse:
        name = Path(image_source).name
        failed = self.fail_on_filename == name
        exps: list[ExplanationResult] = []
        preds: dict[str, ModelPrediction] = {}

        req_models = [ModelId.RESNET18] if request.mode != AnalysisMode.COMPARATIVE else (request.model_ids or [ModelId.RESNET18])
        for m in req_models:
            preds[m.value] = ModelPrediction(
                model_id=m.value,
                architecture=m.value,
                status="failed" if failed else "success",
                normal_probability=None if failed else 0.4,
                pneumonia_probability=None if failed else 0.6,
                predicted_class=None if failed else "PNEUMONIA",
                confidence=None if failed else 0.6,
                applied_threshold=0.5,
            )
            for t in request.explanations:
                heat_p = None
                over_p = None
                raw_p = None
                if request.save_artifacts and not failed:
                    art_dir = Path(self.config.outputs_dir) / "mock_art"
                    art_dir.mkdir(parents=True, exist_ok=True)
                    heat_file = art_dir / f"{name}_{m.value}_{t.value}_h.png"
                    over_file = art_dir / f"{name}_{m.value}_{t.value}_o.png"
                    raw_file = art_dir / f"{name}_{m.value}_{t.value}_r.npz"
                    heat_file.write_bytes(b"png")
                    over_file.write_bytes(b"png")
                    if not self.drop_artifact:
                        raw_file.write_bytes(b"npz")
                    heat_p, over_p, raw_p = str(heat_file), str(over_file), str(raw_file)

                exps.append(
                    ExplanationResult(
                        model_id=m.value,
                        technique=t,
                        status="failed" if failed else "success",
                        explained_target_class="PNEUMONIA",
                        target_class_index=1,
                        attribution_type="non_negative_activation",
                        min_score=0.0,
                        max_score=0.8,
                        mean_abs_score=0.2,
                        heatmap_path=heat_p,
                        overlay_path=over_p,
                        raw_artifact_path=raw_p,
                    )
                )

        return AnalysisResponse(
            request_id="mock123",
            mode=request.mode,
            status="failed" if failed else "success",
            device_used="cpu",
            unvalidated_research_output=True,
            validation=ValidationResult(valid=True, detected_format="PNG", original_width=64, original_height=64),
            suitability=SuitabilityResult(
                outcome=SuitabilityOutcome.UNCERTAIN,
                permitted_to_proceed=True,
                assessment_method="mock",
            ),
            segmentation=SegmentationResult(status="skipped"),
            predictions=preds,
            explanations=exps,
            total_latency_ms=5.0,
            errors=["simulated failure"] if failed else [],
        )


def test_sci008_valid_and_failing_mock_evaluations_report_accurate_summaries_and_exit_codes(
    tmp_path: Path,
) -> None:
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    sha1 = _write_test_png(img1, 100)
    sha2 = _write_test_png(img2, 140)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_name": "mock_public_cohort",
                "source": "synthetic_unit_test",
                "license": "CC0",
                "expected_models": ["resnet18", "densenet121"],
                "default_mode": "comparative",
                "default_explanations": ["gradcam"],
                "default_run_segmentation": False,
                "default_save_artifacts": True,
                "default_compute_attribution_proxy": False,
                "images": [
                    {
                        "relative_path": "img1.png",
                        "sha256": sha1,
                        "reference_label": "NORMAL",
                        "view_type": "frontal",
                        "potential_training_overlap": "none (synthetic)",
                    },
                    {
                        "relative_path": "img2.png",
                        "sha256": sha2,
                        "reference_label": None,
                        "view_type": "frontal",
                        "potential_training_overlap": "none (synthetic)",
                        "explanations": ["gradcam", "gradcam_plus"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg = EngineConfig(outputs_dir=tmp_path / "outputs", allow_uncertain_inputs=True)
    out_report = tmp_path / "report.json"

    # 1. All operations succeed -> exit code 0
    ok_pipe = _MockEvalPipeline(cfg)
    code_ok, rep_ok = run_public_evaluation(manifest_path, pipeline=ok_pipe, output_path=out_report)  # type: ignore[arg-type]
    assert code_ok == 0
    assert out_report.is_file()
    assert rep_ok["summary"]["expected_images"] == 2
    assert rep_ok["summary"]["processed_images"] == 2
    assert rep_ok["summary"]["successful_analyses"] == 2
    assert rep_ok["summary"]["failed_analyses"] == 0
    assert rep_ok["summary"]["skipped_analyses"] == 0
    assert rep_ok["summary"]["expected_model_xai_combinations"] == 6  # (2*1) + (2*2)
    assert rep_ok["summary"]["completed_model_xai_combinations"] == 6
    assert rep_ok["summary"]["missing_or_failed_artifacts"] == []
    assert any("overlap" in lim.lower() for lim in rep_ok["limitations"])

    # 2. Individual image failure prevents exit 0 -> exit code 1
    fail_pipe = _MockEvalPipeline(cfg, fail_on_filename="img2.png")
    code_fail, rep_fail = run_public_evaluation(manifest_path, pipeline=fail_pipe, output_path=out_report)  # type: ignore[arg-type]
    assert code_fail == 1
    assert rep_fail["summary"]["successful_analyses"] == 1
    assert rep_fail["summary"]["failed_analyses"] == 1
    assert rep_fail["summary"]["completed_model_xai_combinations"] == 2
    assert rep_fail["summary"]["failed_model_xai_combinations"] == 4

    # 3. Missing requested artifact prevents exit 0 -> exit code 1
    cfg_missing = EngineConfig(outputs_dir=tmp_path / "outputs_missing_art", allow_uncertain_inputs=True)
    missing_art_pipe = _MockEvalPipeline(cfg_missing, drop_artifact=True)
    code_art, rep_art = run_public_evaluation(manifest_path, pipeline=missing_art_pipe, output_path=out_report)  # type: ignore[arg-type]
    assert code_art == 1
    assert len(rep_art["summary"]["missing_or_failed_artifacts"]) == 6


def test_final_evaluation_rejects_missing_required_operations_and_exceptions(tmp_path):
    sha = _write_test_png(tmp_path / "x.png")
    manifest = tmp_path / "manifest.json"
    obj = {"dataset_name": "unit", "source": "unit", "license": "CC0",
           "expected_models": ["resnet18"], "default_mode": "detailed",
           "default_explanations": ["gradcam"], "default_run_segmentation": True,
           "default_compute_attribution_proxy": True, "default_save_artifacts": False,
           "images": [{"relative_path": "x.png", "sha256": sha,
                       "potential_training_overlap": "none"}]}
    manifest.write_text(json.dumps(obj))
    cfg = EngineConfig(outputs_dir=tmp_path / "outputs")
    pipe = _MockEvalPipeline(cfg)
    code, rep = run_public_evaluation(manifest, pipeline=pipe, output_path=tmp_path / "result.json")
    assert code == 1
    assert rep["summary"]["failed_analyses"] == 1
    assert rep["summary"]["missing_or_failed_operations"] == ["x.png:segmentation", "x.png:attribution_proxy"]
    class Broken(_MockEvalPipeline):
        def analyze(self, *args, **kwargs):
            raise RuntimeError("mock crash")
    code, rep = run_public_evaluation(manifest, pipeline=Broken(cfg), output_path=tmp_path / "result.json")
    assert code == 1 and rep["summary"]["failed_analyses"] == 1
    assert rep["summary"]["processed_images"] == 1
    assert rep["summary"]["failed_model_xai_combinations"] == 1
    obj["default_mode"] = "quick"
    manifest.write_text(json.dumps(obj))
    code, _ = run_public_evaluation(manifest, pipeline=pipe)
    assert code == 2
    obj["images"].append(dict(obj["images"][0]))
    manifest.write_text(json.dumps(obj))
    assert validate_manifest_and_files(manifest)[0] is None
