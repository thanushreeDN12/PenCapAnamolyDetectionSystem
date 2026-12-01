"""Unit tests for the high-throughput DefectDetectionPipeline."""

from __future__ import annotations

import numpy as np
import pytest

from backend.pipeline import (
    DefectDetectionPipeline,
    ThroughputTracker,
    decode_base64_image,
    letterbox_resize,
)
from backend.tests.conftest import FakeDetectionBackend, encode_rgb_to_b64


def test_decode_base64_image_with_and_without_prefix():
    b64_with = encode_rgb_to_b64(320, 240, with_prefix=True)
    b64_without = encode_rgb_to_b64(320, 240, with_prefix=False)

    img1 = decode_base64_image(b64_with)
    img2 = decode_base64_image(b64_without)

    assert img1.shape == (240, 320, 3)
    assert img2.shape == (240, 320, 3)
    assert img1.dtype == np.uint8


def test_decode_base64_image_rejects_invalid_payload():
    with pytest.raises(ValueError):
        decode_base64_image("")
    with pytest.raises(ValueError):
        decode_base64_image("not-valid-base64!!!")


def test_letterbox_resize_preserves_square_target():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, scale, (pad_w, pad_h) = letterbox_resize(img, target_size=640)

    assert padded.shape == (640, 640, 3)
    assert scale == pytest.approx(1.0)
    assert pad_w == 0
    assert pad_h == 80


def test_pipeline_predict_normalizes_bbox_and_flags_uncertainty(temp_settings):
    backend = FakeDetectionBackend(output=(0, 0.45, [160.0, 120.0, 480.0, 360.0]))
    pipeline = DefectDetectionPipeline(temp_settings, backend=backend)

    b64 = encode_rgb_to_b64(640, 480)
    res = pipeline.predict_base64(b64, conf_threshold=0.25)

    assert res.class_id == 0
    assert res.label == "UNCAPPED"
    assert res.confidence == pytest.approx(0.45)
    assert res.uncertain is True
    assert res.mock is False
    assert res.bbox == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-4)
    assert res.bbox_pixel == [160.0, 120.0, 480.0, 360.0]


def test_pipeline_handles_no_detection(temp_settings):
    backend = FakeDetectionBackend(output=None)
    pipeline = DefectDetectionPipeline(temp_settings, backend=backend)

    res = pipeline.predict_base64(encode_rgb_to_b64())
    assert res.class_id == -1
    assert res.label == "NO_PEN_DETECTED"
    assert res.bbox == []


def test_pipeline_mock_fallback_when_no_weights(temp_settings):
    pipeline = DefectDetectionPipeline(temp_settings)
    assert pipeline.backend.is_mock is True

    res = pipeline.predict_base64(encode_rgb_to_b64())
    assert res.mock is True
    assert res.label == "CAPPED"


def test_throughput_tracker_metrics():
    tracker = ThroughputTracker(window_size=10)
    for _ in range(5):
        tracker.record(10.0)  # 100 FPS
    snap = tracker.snapshot()
    assert snap["total_frames"] == 5
    assert snap["current_fps"] == pytest.approx(100.0, rel=1e-2)
    assert snap["avg_latency_ms"] == pytest.approx(10.0)
    assert snap["p95_latency_ms"] == pytest.approx(10.0)
