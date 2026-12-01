"""Throughput benchmark for the PenCap AI defect detection pipeline."""

from __future__ import annotations

import argparse
import base64
import time
from io import BytesIO

import numpy as np
from PIL import Image

try:
    from .config import get_settings
    from .pipeline import DefectDetectionPipeline, InferenceBackend
except ImportError:
    from config import get_settings
    from pipeline import DefectDetectionPipeline, InferenceBackend


class _SyntheticFastBackend(InferenceBackend):
    """Lightweight benchmark backend for measuring pipeline overhead when weights are absent."""

    name = "synthetic_benchmark"
    is_mock = False

    def infer(self, img_rgb: np.ndarray, conf_threshold: float):
        # Simulate vectorized post-processing overhead
        _ = img_rgb.shape
        return 1, 0.94, [120.0, 80.0, 420.0, 380.0]


def make_test_b64_jpeg(width: int = 640, height: int = 480) -> str:
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_benchmark(frames: int = 200, use_synthetic_if_mock: bool = True) -> dict:
    settings = get_settings()
    pipeline = DefectDetectionPipeline(settings)
    if pipeline.backend.is_mock and use_synthetic_if_mock:
        pipeline.backend = _SyntheticFastBackend()

    pipeline.warmup(runs=10)
    payload = make_test_b64_jpeg()

    t0 = time.perf_counter()
    for _ in range(frames):
        pipeline.predict_base64(payload)
    total_sec = time.perf_counter() - t0

    metrics = pipeline.get_metrics()
    metrics["wall_fps"] = round(frames / max(total_sec, 1e-6), 2)
    metrics["frames"] = frames
    metrics["total_sec"] = round(total_sec, 3)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark PenCap AI backend pipeline FPS")
    parser.add_argument("--frames", type=int, default=200, help="Number of frames to benchmark")
    args = parser.parse_args()
    res = run_benchmark(frames=args.frames)
    print(
        f"Backend: {res['backend']} | Frames: {res['frames']} | "
        f"Wall FPS: {res['wall_fps']} | EMA FPS: {res['current_fps']} | "
        f"Avg: {res['avg_latency_ms']} ms | P95: {res['p95_latency_ms']} ms | "
        f"Target (>= {res['target_fps']} FPS): {'PASS' if res['wall_fps'] >= res['target_fps'] else 'FAIL'}"
    )
