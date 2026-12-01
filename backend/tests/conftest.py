"""Shared pytest fixtures for PenCap AI backend tests."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app
from backend.pipeline import InferenceBackend


class FakeDetectionBackend(InferenceBackend):
    """Deterministic inference backend for strict unit testing."""

    name = "fake_yolo"
    is_mock = False

    def __init__(
        self,
        output: Optional[Tuple[int, float, List[float]]] = (1, 0.91, [100.0, 60.0, 300.0, 260.0]),
    ) -> None:
        self._output = output

    def infer(
        self, img_rgb: np.ndarray, conf_threshold: float
    ) -> Optional[Tuple[int, float, List[float]]]:
        if self._output is None:
            return None
        cls_id, conf, xyxy = self._output
        if conf < conf_threshold:
            return None
        return cls_id, conf, xyxy


def encode_rgb_to_b64(width: int = 640, height: int = 480, with_prefix: bool = True) -> str:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[50:200, 100:300] = (20, 180, 90)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}" if with_prefix else b64


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        base_dir=tmp_path,
        model_path=tmp_path / "weights" / "best.pt",
        onnx_model_path=tmp_path / "weights" / "best.onnx",
        dataset_dir=tmp_path / "dataset",
        logs_dir=tmp_path / "logs",
        retrain_min_samples=3,
    )
    settings.ensure_dirs()
    return settings


@pytest.fixture()
def sample_b64() -> str:
    return encode_rgb_to_b64()


@pytest.fixture()
def client(temp_settings: Settings):
    app = create_app(temp_settings)
    with TestClient(app) as test_client:
        yield test_client
