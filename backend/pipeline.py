"""High-throughput defect detection inference pipeline."""

from __future__ import annotations

import base64
import binascii
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import onnxruntime as ort

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    from .config import Settings
except ImportError:
    from config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionResult:
    class_id: int
    label: str
    confidence: float
    bbox: List[float]
    bbox_pixel: List[float]
    mock: bool = False
    inference_ms: float = 0.0
    fps: float = 0.0
    uncertain: bool = False
    message: Optional[str] = None


def decode_base64_image(b64_payload: str) -> np.ndarray:
    """Decode base64 image string into an RGB uint8 numpy array.

    Uses OpenCV ``cv2.imdecode`` when available for low-latency decoding,
    falling back to Pillow otherwise.
    """
    if not b64_payload or not b64_payload.strip():
        raise ValueError("Empty image payload")

    payload = b64_payload.split(",", 1)[1] if "," in b64_payload else b64_payload
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc

    if not raw_bytes:
        raise ValueError("Decoded image payload is empty")

    if CV2_AVAILABLE:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Unable to decode image bytes: {exc}") from exc


def letterbox_resize(
    img_rgb: np.ndarray, target_size: int = 640
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize and pad image to square ``target_size`` preserving aspect ratio."""
    h, w = img_rgb.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    if CV2_AVAILABLE:
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = np.asarray(
            Image.fromarray(img_rgb).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.uint8,
        )

    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
    return canvas, scale, (pad_w, pad_h)


class ThroughputTracker:
    """Thread-safe sliding-window latency and FPS telemetry tracker."""

    def __init__(self, window_size: int = 200) -> None:
        self._lock = threading.Lock()
        self._latencies_ms: Deque[float] = deque(maxlen=window_size)
        self._total_frames: int = 0
        self._ema_fps: float = 0.0
        self._peak_fps: float = 0.0

    def record(self, latency_ms: float) -> float:
        inst_fps = 1000.0 / max(latency_ms, 1e-3)
        with self._lock:
            self._total_frames += 1
            self._latencies_ms.append(latency_ms)
            if self._ema_fps == 0.0:
                self._ema_fps = inst_fps
            else:
                self._ema_fps = 0.2 * inst_fps + 0.8 * self._ema_fps
            if self._ema_fps > self._peak_fps:
                self._peak_fps = self._ema_fps
            return self._ema_fps

    def snapshot(self) -> Dict[str, float]:
        with self._lock:
            if not self._latencies_ms:
                return {
                    "total_frames": 0,
                    "current_fps": 0.0,
                    "peak_fps": 0.0,
                    "avg_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                }
            arr = np.fromiter(self._latencies_ms, dtype=np.float64)
            avg_ms = float(arr.mean())
            p95_ms = float(np.percentile(arr, 95))
            return {
                "total_frames": self._total_frames,
                "current_fps": round(self._ema_fps, 2),
                "peak_fps": round(self._peak_fps, 2),
                "avg_latency_ms": round(avg_ms, 3),
                "p95_latency_ms": round(p95_ms, 3),
            }


class InferenceBackend(ABC):
    """Abstract model inference backend."""

    name: str = "abstract"
    is_mock: bool = False

    @abstractmethod
    def infer(
        self, img_rgb: np.ndarray, conf_threshold: float
    ) -> Optional[Tuple[int, float, List[float]]]:
        """Return ``(class_id, confidence, [x1, y1, x2, y2])`` or ``None``."""


class YOLOBackend(InferenceBackend):
    """Ultralytics YOLO PyTorch backend."""

    name = "yolo_pt"
    is_mock = False

    def __init__(self, weights_path: Path, imgsz: int = 640) -> None:
        self._model = YOLO(str(weights_path))
        self._imgsz = imgsz

    def infer(
        self, img_rgb: np.ndarray, conf_threshold: float
    ) -> Optional[Tuple[int, float, List[float]]]:
        results = self._model(
            img_rgb, conf=conf_threshold, imgsz=self._imgsz, verbose=False
        )
        result = results[0]
        if len(result.boxes) == 0:
            return None
        boxes = result.boxes
        best_idx = int(boxes.conf.argmax())
        cls_id = int(boxes.cls[best_idx])
        conf = float(boxes.conf[best_idx])
        xyxy = [float(v) for v in boxes.xyxy[best_idx].tolist()]
        return cls_id, conf, xyxy


class ONNXBackend(InferenceBackend):
    """ONNX Runtime backend optimized for high-throughput Linux CPU/GPU inference."""

    name = "onnxruntime"
    is_mock = False

    def __init__(self, onnx_path: Path, imgsz: int = 640, threads: int = 4) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = set(ort.get_available_providers())
        selected = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(onnx_path), opts, providers=selected)
        self._input_name = self._session.get_inputs()[0].name
        self._imgsz = imgsz

    def infer(
        self, img_rgb: np.ndarray, conf_threshold: float
    ) -> Optional[Tuple[int, float, List[float]]]:
        padded, scale, (pad_w, pad_h) = letterbox_resize(img_rgb, self._imgsz)
        blob = np.transpose(padded, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
        blob = np.expand_dims(blob, axis=0)

        outputs = self._session.run(None, {self._input_name: blob})
        preds = np.squeeze(outputs[0])
        if preds.ndim == 1:
            preds = np.expand_dims(preds, axis=0)
        # Support YOLOv8 (4+nc, N) or (N, 4+nc)
        if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 16:
            preds = preds.T

        if preds.shape[1] < 6:
            return None

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(class_scores)), cls_ids]

        mask = confs >= conf_threshold
        if not np.any(mask):
            return None

        best_local = int(np.argmax(confs[mask]))
        best_idx = int(np.flatnonzero(mask)[best_local])
        cx, cy, bw, bh = boxes_cxcywh[best_idx]
        x1 = float((cx - bw / 2.0 - pad_w) / scale)
        y1 = float((cy - bh / 2.0 - pad_h) / scale)
        x2 = float((cx + bw / 2.0 - pad_w) / scale)
        y2 = float((cy + bh / 2.0 - pad_h) / scale)
        h, w = img_rgb.shape[:2]
        x1 = max(0.0, min(float(w), x1))
        y1 = max(0.0, min(float(h), y1))
        x2 = max(0.0, min(float(w), x2))
        y2 = max(0.0, min(float(h), y2))
        return int(cls_ids[best_idx]), float(confs[best_idx]), [x1, y1, x2, y2]


class MockBackend(InferenceBackend):
    """Fallback backend when trained weights are not yet placed."""

    name = "mock"
    is_mock = True

    def infer(
        self, img_rgb: np.ndarray, conf_threshold: float
    ) -> Optional[Tuple[int, float, List[float]]]:
        return None


class DefectDetectionPipeline:
    """End-to-end optimized defect detection pipeline with warmup and telemetry."""

    def __init__(
        self,
        settings: Settings,
        backend: Optional[InferenceBackend] = None,
    ) -> None:
        self.settings = settings
        self.tracker = ThroughputTracker()
        self._lock = threading.RLock()
        self.backend: InferenceBackend = backend or self._load_best_backend()

    def _load_best_backend(self) -> InferenceBackend:
        if (
            self.settings.prefer_onnx
            and ONNX_AVAILABLE
            and self.settings.onnx_model_path.exists()
        ):
            try:
                backend = ONNXBackend(
                    self.settings.onnx_model_path,
                    imgsz=self.settings.image_size,
                    threads=self.settings.onnx_threads,
                )
                logger.info("Loaded ONNX backend: %s", self.settings.onnx_model_path)
                return backend
            except Exception as exc:
                logger.warning("Failed to load ONNX backend: %s", exc)

        if YOLO_AVAILABLE and self.settings.model_path.exists():
            try:
                backend = YOLOBackend(
                    self.settings.model_path, imgsz=self.settings.image_size
                )
                logger.info("Loaded YOLO PyTorch backend: %s", self.settings.model_path)
                return backend
            except Exception as exc:
                logger.warning("Failed to load YOLO backend: %s", exc)

        logger.warning(
            "Model weights not found at %s or %s; running in mock mode.",
            self.settings.onnx_model_path,
            self.settings.model_path,
        )
        return MockBackend()

    def reload_model(self) -> str:
        """Reload model weights (used after active-learning retraining)."""
        with self._lock:
            self.backend = self._load_best_backend()
            self.warmup(runs=2)
            return self.backend.name

    def warmup(self, runs: int = 3) -> None:
        """Run dummy frames through the pipeline to warm JIT/ONNX caches."""
        if self.backend.is_mock:
            return
        dummy = np.zeros(
            (self.settings.image_size, self.settings.image_size, 3), dtype=np.uint8
        )
        for _ in range(runs):
            try:
                self.backend.infer(dummy, self.settings.default_conf_threshold)
            except Exception as exc:
                logger.debug("Warmup iteration skipped: %s", exc)
                break

    def predict_image_array(
        self, img_rgb: np.ndarray, conf_threshold: Optional[float] = None
    ) -> DetectionResult:
        """Run inference on an already-decoded RGB numpy array."""
        thresh = (
            self.settings.default_conf_threshold
            if conf_threshold is None
            else conf_threshold
        )
        t0 = time.perf_counter()

        with self._lock:
            backend = self.backend
            if backend.is_mock:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                fps = self.tracker.record(elapsed_ms)
                return DetectionResult(
                    class_id=1,
                    label="CAPPED",
                    confidence=0.0,
                    bbox=[],
                    bbox_pixel=[],
                    mock=True,
                    inference_ms=round(elapsed_ms, 3),
                    fps=round(fps, 2),
                    uncertain=False,
                    message=f"Model not loaded. Place best.pt at {self.settings.model_path}",
                )

            raw = backend.infer(img_rgb, thresh)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps = self.tracker.record(elapsed_ms)

        if raw is None:
            return DetectionResult(
                class_id=-1,
                label="NO_PEN_DETECTED",
                confidence=0.0,
                bbox=[],
                bbox_pixel=[],
                mock=False,
                inference_ms=round(elapsed_ms, 3),
                fps=round(fps, 2),
                uncertain=False,
            )

        cls_id, conf, xyxy = raw
        h, w = img_rgb.shape[:2]
        x1, y1, x2, y2 = xyxy
        bbox_norm = [
            round((x1 + x2) / 2.0 / w, 6),
            round((y1 + y2) / 2.0 / h, 6),
            round((x2 - x1) / w, 6),
            round((y2 - y1) / h, 6),
        ]
        label = self.settings.classes.get(cls_id, "UNKNOWN")
        uncertain = (
            self.settings.uncertainty_low <= conf < self.settings.uncertainty_high
        )

        return DetectionResult(
            class_id=cls_id,
            label=label,
            confidence=round(conf, 4),
            bbox=bbox_norm,
            bbox_pixel=[round(v, 1) for v in xyxy],
            mock=False,
            inference_ms=round(elapsed_ms, 3),
            fps=round(fps, 2),
            uncertain=uncertain,
        )

    def predict_base64(
        self, b64_image: str, conf_threshold: Optional[float] = None
    ) -> DetectionResult:
        """Decode base64 image and run end-to-end detection."""
        t0 = time.perf_counter()
        img_rgb = decode_base64_image(b64_image)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        res = self.predict_image_array(img_rgb, conf_threshold=conf_threshold)
        total_ms = round(res.inference_ms + decode_ms, 3)
        return DetectionResult(
            class_id=res.class_id,
            label=res.label,
            confidence=res.confidence,
            bbox=res.bbox,
            bbox_pixel=res.bbox_pixel,
            mock=res.mock,
            inference_ms=total_ms,
            fps=res.fps,
            uncertain=res.uncertain,
            message=res.message,
        )

    def get_metrics(self) -> Dict[str, object]:
        snap = self.tracker.snapshot()
        return {
            "backend": self.backend.name,
            "total_frames": int(snap["total_frames"]),
            "current_fps": snap["current_fps"],
            "peak_fps": snap["peak_fps"],
            "avg_latency_ms": snap["avg_latency_ms"],
            "p95_latency_ms": snap["p95_latency_ms"],
            "target_fps": self.settings.target_fps,
            "target_met": snap["current_fps"] >= self.settings.target_fps
            if snap["total_frames"] > 0
            else False,
        }
