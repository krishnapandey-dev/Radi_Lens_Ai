"""Benchmark classifiers, lung segmentation, XAI methods, and end-to-end latency/RAM on CPU."""

from __future__ import annotations

import gc
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EngineConfig
from backend.ml.classification import predict_single
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.explainability.gradcam_plus import explain_gradcam_plus
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.explainability.shap_explainer import explain_shap
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter
from backend.schemas import AnalysisMode, AnalysisRequest, XAITechnique


def build_synthetic_xray(width: int = 512, height: int = 512) -> Image.Image:
    """Create a deterministic synthetic chest-like radiograph for technical benchmarking."""
    yy, xx = np.mgrid[0:height, 0:width]
    canvas = np.full((height, width), 175.0, dtype=np.float32)
    # Dark elliptical lung fields inside brighter thorax
    left_lung = ((xx - width * 0.34) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    right_lung = ((xx - width * 0.66) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    canvas[left_lung] = 45.0
    canvas[right_lung] = 52.0
    # Mild synthetic focal opacity inside right lung
    opacity = ((xx - width * 0.66) / (width * 0.06)) ** 2 + ((yy - height * 0.56) / (height * 0.07)) ** 2 <= 1.0
    canvas[opacity] = 110.0
    rng = np.random.default_rng(42)
    noisy = np.clip(canvas + rng.normal(0.0, 5.0, size=canvas.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, mode="L").convert("RGB")


def rss_mb(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def get_machine_info() -> dict:
    cpu_brand = platform.processor()
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            cpu_brand = out
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": "cpu",
    }


def main() -> int:
    proc = psutil.Process(os.getpid())
    config = EngineConfig(device_preference="cpu", cache_models=True)
    registry = ModelRegistry(config=config)
    synth_img = build_synthetic_xray(512, 512)

    buf = io.BytesIO()
    synth_img.save(buf, format="PNG")
    synth_bytes = buf.getvalue()

    baseline_rss = rss_mb(proc)
    peak_rss = baseline_rss

    def update_peak() -> float:
        nonlocal peak_rss
        cur = rss_mb(proc)
        if cur > peak_rss:
            peak_rss = cur
        return cur

    classifier_results: dict[str, dict] = {}
    xai_results: dict[str, dict[str, dict]] = {}

    # 1. Benchmark each classifier independently (unloaded between models to measure isolated footprint)
    for model_id in registry.supported_models:
        gc.collect()
        rss_before = rss_mb(proc)

        t_load0 = time.perf_counter()
        entry = registry.get_model(model_id)
        load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
        rss_after_load = update_peak()

        tensor, rgb_224 = prepare_classifier_inputs(synth_img, entry.registration.preprocessing)

        # Cold-start inference
        cold_pred = predict_single(entry, tensor)
        update_peak()

        # Warmed-up inference (5 runs)
        warm_times: list[float] = []
        for _ in range(5):
            wp = predict_single(entry, tensor)
            if wp.latency_ms is not None:
                warm_times.append(wp.latency_ms)
        update_peak()

        classifier_results[model_id] = {
            "checkpoint_size_mb": round(entry.metadata.file_size_bytes / (1024 * 1024), 2),
            "parameter_count": entry.metadata.parameter_count,
            "load_time_ms": load_ms,
            "cold_inference_ms": cold_pred.latency_ms,
            "warm_inference_mean_ms": round(float(np.mean(warm_times)), 2),
            "warm_inference_min_ms": round(float(np.min(warm_times)), 2),
            "rss_before_load_mb": rss_before,
            "rss_after_load_mb": rss_after_load,
            "rss_delta_mb": round(rss_after_load - rss_before, 2),
        }

        # XAI latency for this model (bounded CPU budgets)
        model_xai: dict[str, dict] = {}
        for tech, fn in [
            ("gradcam", lambda: explain_gradcam(entry, tensor, synth_img, target_class_index=1, save_artifacts=False, config=config)),
            ("gradcam_plus", lambda: explain_gradcam_plus(entry, tensor, synth_img, target_class_index=1, save_artifacts=False, config=config)),
            ("lime", lambda: explain_lime(entry, rgb_224, synth_img, target_class_index=1, num_samples=60, save_artifacts=False, config=config)),
            ("shap", lambda: explain_shap(entry, rgb_224, synth_img, target_class_index=1, max_evals=32, batch_size=8, save_artifacts=False, config=config)),
        ]:
            res = fn()
            cur_rss = update_peak()
            model_xai[tech] = {
                "status": res.status,
                "execution_time_ms": res.execution_time_ms,
                "rss_mb": cur_rss,
                "error": res.error,
            }
        xai_results[model_id] = model_xai
        registry.unload_model(model_id)
        gc.collect()

    # 2. Benchmark Lung Segmentation
    segmenter = LungSegmenter(config=config)
    seg_cold = segmenter.segment(synth_img, save_artifacts=False)
    update_peak()
    seg_warm_times: list[float] = []
    for _ in range(2):
        sw = segmenter.segment(synth_img, save_artifacts=False)
        if sw.result.latency_ms is not None:
            seg_warm_times.append(sw.result.latency_ms)
    update_peak()

    segmentation_bench = {
        "cold_status": seg_cold.result.status,
        "cold_total_ms": seg_cold.result.latency_ms,
        "warm_mean_ms": round(float(np.mean(seg_warm_times)), 2) if seg_warm_times else None,
        "rss_after_seg_mb": rss_mb(proc),
    }

    # 3. End-to-end Pipeline latency (Quick & Comparative without XAI overhead)
    pipeline = RadiLensPipeline(config=config, registry=registry, segmenter=segmenter)
    quick_resp = pipeline.analyze(
        synth_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id="resnet18",
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    )
    update_peak()

    comp_resp = pipeline.analyze(
        synth_bytes,
        AnalysisRequest(
            mode=AnalysisMode.COMPARATIVE,
            explanations=[],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    )
    update_peak()

    report = {
        "machine": get_machine_info(),
        "baseline_rss_mb": baseline_rss,
        "peak_rss_mb": peak_rss,
        "classifiers": classifier_results,
        "segmentation": segmentation_bench,
        "xai": xai_results,
        "end_to_end": {
            "quick_resnet18_seg_gradcam_ms": quick_resp.total_latency_ms,
            "comparative_all4_seg_ms": comp_resp.total_latency_ms,
        },
        "xai_budget_note": "LIME benchmarked at num_samples=60; SHAP PartitionExplainer benchmarked at max_evals=32, batch_size=8.",
    }

    out_dir = config.outputs_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase1_cpu_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
