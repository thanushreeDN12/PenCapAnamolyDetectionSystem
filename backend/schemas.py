"""Pydantic schemas for FastAPI request and response validation."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    image: str = Field(..., min_length=1, description="Base64-encoded image (with or without data URI prefix)")
    conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0, description="Detection confidence threshold")

    @field_validator("image")
    @classmethod
    def image_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("image payload must not be empty")
        return v


class PredictResponse(BaseModel):
    class_id: int
    label: str
    confidence: float
    bbox: List[float] = Field(default_factory=list)
    bbox_pixel: List[float] = Field(default_factory=list)
    mock: bool = False
    inference_ms: float = 0.0
    fps: float = 0.0
    uncertain: bool = False
    message: Optional[str] = None


class SaveRequest(BaseModel):
    image: str = Field(..., min_length=1, description="Base64-encoded image")
    class_id: int = Field(..., ge=0, le=1, description="0 = UNCAPPED, 1 = CAPPED")
    bbox: List[float] = Field(default_factory=list, description="Normalized YOLO bbox [cx, cy, w, h]")
    image_id: Optional[str] = None
    was_corrected: bool = False
    predicted_conf: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, v: List[float]) -> List[float]:
        if v and len(v) != 4:
            raise ValueError("bbox must contain exactly 4 normalized values [cx, cy, w, h]")
        for coord in v:
            if not (0.0 <= coord <= 1.0):
                raise ValueError("bbox coordinates must be normalized in [0.0, 1.0]")
        return v


class SaveResponse(BaseModel):
    status: str
    image_id: str
    queued_for_retrain: bool = False
    total_saved: int = 0


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    backend: str
    yolo_available: bool
    onnx_available: bool
    target_fps: float
    timestamp: str


class StatsResponse(BaseModel):
    total_saved: int
    capped: int
    uncapped: int
    timestamp: str


class MetricsResponse(BaseModel):
    backend: str
    total_frames: int
    current_fps: float
    peak_fps: float
    avg_latency_ms: float
    p95_latency_ms: float
    target_fps: float
    target_met: bool


class ActiveLearningStatusResponse(BaseModel):
    total_labeled_samples: int
    queued_samples: int
    min_samples_for_retrain: int
    ready_for_retrain: bool
    last_retrain_timestamp: Optional[str] = None
    retrain_count: int = 0


class RetrainRequest(BaseModel):
    epochs: int = Field(default=10, ge=1, le=200)
    imgsz: int = Field(default=640, ge=128, le=1280)
    export_onnx: bool = True
    force: bool = False


class RetrainResponse(BaseModel):
    status: str
    message: str
    train_samples: int = 0
    val_samples: int = 0
    data_yaml: Optional[str] = None
    weights_path: Optional[str] = None
    onnx_path: Optional[str] = None
