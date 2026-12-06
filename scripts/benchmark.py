"""Benchmark Phase 1.1 classifiers, validation, suitability, segmentation, XAI, and cached vs uncached memory."""

from __future__ import annotations

import gc
import io
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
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
from backend.ml.explainability import render_signed_diverging_overlays
from backend.ml.explainability.gradcam import explain_gradcam
from backend.ml.explainability.gradcam_plus import explain_gradcam_plus
from backend.ml.explainability.lime_explainer import explain_lime
from backend.ml.explainability.shap_explainer import explain_shap
from backend.ml.geometry import compute_spatial_transform, inverse_map_to_original
from backend.ml.pipeline import RadiLensPipeline
from backend.ml.preprocessing import prepare_classifier_inputs
from backend.ml.registry import ModelRegistry
from backend.ml.segmentation import LungSegmenter
from backend.ml.suitability import ChestXRaySuitabilityAssessor
from backend.ml.validation import validate_and_load_image
from backend.schemas import AnalysisMode, AnalysisRequest, ModelId, XAITechnique


def build_synthetic_xray(width: int = 512, height: int = 512) -> Image.Image:
    """Create a deterministic synthetic chest-like radiograph for technical benchmarking."""
    yy, xx = np.mgrid[0:height, 0:width]
    canvas = np.full((height, width), 175.0, dtype=np.float32)
    left_lung = ((xx - width * 0.34) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    right_lung = ((xx - width * 0.66) / (width * 0.14)) ** 2 + ((yy - height * 0.48) / (height * 0.28)) ** 2 <= 1.0
    canvas[left_lung] = 45.0
    canvas[right_lung] = 52.0
    opacity = ((xx - width * 0.66) / (width * 0.06)) ** 2 + ((yy - height * 0.56) / (height * 0.07)) ** 2 <= 1.0
    canvas[opacity] = 110.0
    rng = np.random.default_rng(42)
    noisy = np.clip(canvas + rng.normal(0.0, 5.0, size=canvas.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, mode="L").convert("RGB")


def rss_mb(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def child_peak_rss_mb() -> float:
    """Return process peak resident set size in MB (macOS ru_maxrss is in bytes)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(ru / (1024 * 1024), 2)
    return round(ru / 1024, 2)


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


def _run_isolated_comparative_worker(cache_models: bool) -> dict:
    """Run a clean isolated comparative inference benchmark inside its own OS process."""
    synth_img = build_synthetic_xray(512, 512)
    buf = io.BytesIO()
    synth_img.save(buf, format="PNG")
    synth_bytes = buf.getvalue()

    cfg = EngineConfig(
        device_preference="cpu",
        cache_models=cache_models,
        max_cached_models=4 if cache_models else 0,
        allow_uncertain_inputs=True,
    )
    pipeline = RadiLensPipeline(config=cfg)
    req = AnalysisRequest(
        mode=AnalysisMode.COMPARATIVE,
        explanations=[],
        run_segmentation=True,
        save_artifacts=False,
        is_synthetic_test_input=True,
    )
    t0 = time.perf_counter()
    resp = pipeline.analyze(synth_bytes, req, trusted_reviewed_input=True)
    cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    resp2 = pipeline.analyze(synth_bytes, req, trusted_reviewed_input=True)
    warm_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    proc = psutil.Process(os.getpid())
    return {
        "cache_models": cache_models,
        "cold_comparative_ms": cold_ms,
        "second_run_comparative_ms": warm_ms,
        "cold_status": resp.status,
        "second_status": resp2.status,
        "end_rss_mb": rss_mb(proc),
        "peak_rss_mb": child_peak_rss_mb(),
    }


def _run_uncached_transition_worker() -> dict:
    """Measure uncached model transition RSS, weakref releases, and repeated-run memory."""
    synth_img = build_synthetic_xray(512, 512)
    buf = io.BytesIO()
    synth_img.save(buf, format="PNG")
    synth_bytes = buf.getvalue()

    cfg = EngineConfig(
        device_preference="cpu",
        cache_models=False,
        max_cached_models=0,
        allow_uncertain_inputs=True,
    )
    registry = ModelRegistry(config=cfg)
    orig_load = registry._load_fresh_entry
    proc = psutil.Process(os.getpid())

    prior_refs: list[tuple[str, weakref.ref]] = []
    transitions: list[dict] = []

    def _spy_load(model_id: str, device_override: str | None = None):
        gc.collect()
        alive_before = [pid for pid, ref in prior_refs if ref() is not None]
        rss_before = rss_mb(proc)
        entry, key = orig_load(model_id, device_override=device_override)
        prior_refs.append((model_id, weakref.ref(entry.model)))
        transitions.append(
            {
                "loading_model": model_id,
                "previous_models_alive": alive_before,
                "rss_before_load_mb": rss_before,
                "rss_after_load_mb": rss_mb(proc),
            }
        )
        return entry, key

    registry._load_fresh_entry = _spy_load  # type: ignore[method-assign]
    pipeline = RadiLensPipeline(config=cfg, registry=registry)
    req = AnalysisRequest(
        mode=AnalysisMode.COMPARATIVE,
        model_ids=[ModelId.RESNET18, ModelId.DENSENET121, ModelId.VGG16, ModelId.DAVIT_TINY],
        explanations=[XAITechnique.GRADCAM],
        run_segmentation=False,
        save_artifacts=False,
        is_synthetic_test_input=True,
    )

    t0 = time.perf_counter()
    resp1 = pipeline.analyze(synth_bytes, req, trusted_reviewed_input=True)
    run1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    gc.collect()
    run1_end_rss = rss_mb(proc)

    t1 = time.perf_counter()
    resp2 = pipeline.analyze(synth_bytes, req, trusted_reviewed_input=True)
    run2_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    gc.collect()
    run2_end_rss = rss_mb(proc)

    alive_after = [pid for pid, ref in prior_refs if ref() is not None]
    return {
        "run1_status": resp1.status,
        "run2_status": resp2.status,
        "run1_ms": run1_ms,
        "run2_ms": run2_ms,
        "run1_end_rss_mb": run1_end_rss,
        "run2_end_rss_mb": run2_end_rss,
        "peak_rss_mb": child_peak_rss_mb(),
        "models_alive_at_end": alive_after,
        "transitions": transitions,
    }


def _run_concurrent_singleflight_worker() -> dict:
    """Measure concurrent cold-start single-flight loading for the same model key."""
    cfg = EngineConfig(
        device_preference="cpu",
        cache_models=True,
        max_cached_models=2,
        cache_wait_timeout_seconds=15.0,
    )
    registry = ModelRegistry(config=cfg)
    orig_load = registry._load_fresh_entry
    load_count = {"resnet18": 0}
    count_lock = threading.Lock()
    observed_cache_sizes: list[int] = []

    def _spy_load(model_id: str, device_override: str | None = None):
        with count_lock:
            load_count[model_id] = load_count.get(model_id, 0) + 1
        return orig_load(model_id, device_override=device_override)

    registry._load_fresh_entry = _spy_load  # type: ignore[method-assign]
    num_threads = 6
    barrier = threading.Barrier(num_threads)

    def _worker(_idx: int) -> int:
        barrier.wait(timeout=10.0)
        with registry.acquire_model("resnet18") as entry:
            observed_cache_sizes.append(len(registry.cached_model_ids()))
            return id(entry.model)

    proc = psutil.Process(os.getpid())
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        model_ids = list(pool.map(_worker, range(num_threads)))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "concurrent_threads": num_threads,
        "target_model": "resnet18",
        "actual_checkpoint_loads": load_count["resnet18"],
        "distinct_model_instances": len(set(model_ids)),
        "max_observed_cache_size": max(observed_cache_sizes) if observed_cache_sizes else 0,
        "final_cached_models": registry.cached_model_ids(),
        "final_active_leases": registry.active_lease_count("resnet18"),
        "final_inflight_keys": registry.inflight_load_keys(),
        "elapsed_ms": elapsed_ms,
        "end_rss_mb": rss_mb(proc),
        "peak_rss_mb": child_peak_rss_mb(),
    }


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-comparative":
        cache_flag = sys.argv[2].lower() == "true"
        print(json.dumps(_run_isolated_comparative_worker(cache_flag)))
        return 0
    if len(sys.argv) == 2 and sys.argv[1] == "--worker-uncached-transitions":
        print(json.dumps(_run_uncached_transition_worker()))
        return 0
    if len(sys.argv) == 2 and sys.argv[1] == "--worker-concurrent-singleflight":
        print(json.dumps(_run_concurrent_singleflight_worker()))
        return 0

    proc = psutil.Process(os.getpid())
    config = EngineConfig(
        device_preference="cpu",
        cache_models=True,
        allow_uncertain_inputs=True,
    )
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

    # 0. Image validation and suitability latency (mean of 10 runs)
    val_times: list[float] = []
    suit_times: list[float] = []
    assessor = ChestXRaySuitabilityAssessor(config=config)
    for _ in range(10):
        tv0 = time.perf_counter()
        v_res, dec_img = validate_and_load_image(synth_bytes, config=config)
        val_times.append((time.perf_counter() - tv0) * 1000.0)
        assert v_res.valid and dec_img is not None
        ts0 = time.perf_counter()
        _ = assessor.assess(dec_img, config=config)
        suit_times.append((time.perf_counter() - ts0) * 1000.0)

    # 0b. Geometric inverse mapping & signed visualization overhead (mean of 10 runs on 512x512)
    geom_times: list[float] = []
    signed_viz_times: list[float] = []
    dummy_224 = np.linspace(-0.5, 0.8, 224 * 224, dtype=np.float32).reshape(224, 224)
    sample_spec = registry.get_registration("resnet18").preprocessing
    for _ in range(10):
        tg0 = time.perf_counter()
        stf = compute_spatial_transform(512, 512, sample_spec)
        aligned_s, obs_s = inverse_map_to_original(dummy_224, stf, interpolation="continuous")
        geom_times.append((time.perf_counter() - tg0) * 1000.0)

        tsv0 = time.perf_counter()
        _ = render_signed_diverging_overlays(synth_img, aligned_s, obs_s, v_abs_max=0.8)
        signed_viz_times.append((time.perf_counter() - tsv0) * 1000.0)

    classifier_results: dict[str, dict] = {}
    xai_results: dict[str, dict[str, dict]] = {}

    # 1. Benchmark each classifier and its 4 XAI algorithms with Phase 1 equivalent budgets
    for model_id in registry.supported_models:
        gc.collect()
        rss_before = rss_mb(proc)

        t_load0 = time.perf_counter()
        entry = registry.get_model(model_id)
        load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
        rss_after_load = update_peak()

        tensor, rgb_224, tf = prepare_classifier_inputs(synth_img, entry.registration.preprocessing)
        cold_pred = predict_single(entry, tensor)
        update_peak()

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
        }

        model_xai: dict[str, dict] = {}
        for tech, fn in [
            ("gradcam", lambda: explain_gradcam(entry, tensor, synth_img, target_class_index=1, spatial_transform=tf, save_artifacts=True, artifact_prefix="bench", config=config)),
            ("gradcam_plus", lambda: explain_gradcam_plus(entry, tensor, synth_img, target_class_index=1, spatial_transform=tf, save_artifacts=True, artifact_prefix="bench", config=config)),
            ("lime", lambda: explain_lime(entry, rgb_224, synth_img, target_class_index=1, num_samples=60, spatial_transform=tf, save_artifacts=True, artifact_prefix="bench", config=config)),
            ("shap", lambda: explain_shap(entry, rgb_224, synth_img, target_class_index=1, max_evals=32, batch_size=8, spatial_transform=tf, save_artifacts=True, artifact_prefix="bench", config=config)),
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

    # 2. Segmentation & Quick end-to-end latency
    segmenter = LungSegmenter(config=config)
    seg_cold = segmenter.segment(synth_img, save_artifacts=False)
    update_peak()
    seg_warm_times: list[float] = []
    for _ in range(2):
        sw = segmenter.segment(synth_img, save_artifacts=False)
        if sw.result.latency_ms is not None:
            seg_warm_times.append(sw.result.latency_ms)
    update_peak()

    pipeline = RadiLensPipeline(config=config, registry=registry, segmenter=segmenter)
    quick_resp = pipeline.analyze(
        synth_bytes,
        AnalysisRequest(
            mode=AnalysisMode.QUICK,
            primary_model_id=ModelId.RESNET18,
            explanations=[XAITechnique.GRADCAM],
            run_segmentation=True,
            save_artifacts=False,
            is_synthetic_test_input=True,
        ),
    trusted_reviewed_input=True,
    )
    update_peak()

    # 3. Separate isolated subprocesses for Cached vs Uncached comparative memory & latency
    cached_proc_out = subprocess.check_output(
        [sys.executable, __file__, "--worker-comparative", "true"],
        text=True,
    )
    uncached_proc_out = subprocess.check_output(
        [sys.executable, __file__, "--worker-comparative", "false"],
        text=True,
    )
    cached_comparative = json.loads(cached_proc_out)
    uncached_comparative = json.loads(uncached_proc_out)

    # 4. Backlog 1.1.A lifecycle transition memory & single-flight concurrency benchmarks
    uncached_transitions_out = subprocess.check_output(
        [sys.executable, __file__, "--worker-uncached-transitions"],
        text=True,
    )
    concurrent_singleflight_out = subprocess.check_output(
        [sys.executable, __file__, "--worker-concurrent-singleflight"],
        text=True,
    )
    uncached_transitions = json.loads(uncached_transitions_out)
    concurrent_singleflight = json.loads(concurrent_singleflight_out)

    report = {
        "machine": get_machine_info(),
        "baseline_rss_mb": baseline_rss,
        "peak_rss_mb": peak_rss,
        "validation_mean_ms": round(float(np.mean(val_times)), 2),
        "suitability_mean_ms": round(float(np.mean(suit_times)), 2),
        "geometric_inverse_map_mean_ms": round(float(np.mean(geom_times)), 2),
        "signed_visualization_render_mean_ms": round(float(np.mean(signed_viz_times)), 2),
        "classifiers": classifier_results,
        "segmentation": {
            "cold_status": seg_cold.result.status,
            "cold_total_ms": seg_cold.result.latency_ms,
            "warm_mean_ms": round(float(np.mean(seg_warm_times)), 2) if seg_warm_times else None,
            "rss_after_seg_mb": rss_mb(proc),
        },
        "xai": xai_results,
        "end_to_end": {
            "quick_resnet18_seg_gradcam_ms": quick_resp.total_latency_ms,
            "comparative_cached": cached_comparative,
            "comparative_uncached": uncached_comparative,
        },
        "backlog_1_1_a": {
            "uncached_transitions_and_repeated": uncached_transitions,
            "concurrent_same_model_singleflight": concurrent_singleflight,
        },
        "xai_budget_note": "LIME num_samples=60; SHAP PartitionExplainer max_evals=32, batch_size=8; XAI loop includes save_artifacts=True (.png overlays + compressed .npz).",
    }

    out_dir = config.outputs_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase1_2_cpu_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    backlog_out_path = out_dir / "backlog_1_1_a_benchmark.json"
    backlog_out_path.write_text(
        json.dumps(
            {
                "machine": report["machine"],
                "comparative_cached": cached_comparative,
                "comparative_uncached": uncached_comparative,
                "uncached_transitions_and_repeated": uncached_transitions,
                "concurrent_same_model_singleflight": concurrent_singleflight,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
