"""FastAPI application entrypoint for PenCap AI manufacturing defect detection."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

try:
    from .active_learning import ActiveLearningManager
    from .config import Settings, get_settings
    from .pipeline import (
        ONNX_AVAILABLE,
        YOLO_AVAILABLE,
        DefectDetectionPipeline,
        decode_base64_image,
    )
    from .schemas import (
        ActiveLearningStatusResponse,
        HealthResponse,
        MetricsResponse,
        PredictRequest,
        PredictResponse,
        RetrainRequest,
        RetrainResponse,
        SaveRequest,
        SaveResponse,
        StatsResponse,
    )
    from .storage import DatasetRepository
except ImportError:
    from active_learning import ActiveLearningManager
    from config import Settings, get_settings
    from pipeline import (
        ONNX_AVAILABLE,
        YOLO_AVAILABLE,
        DefectDetectionPipeline,
        decode_base64_image,
    )
    from schemas import (
        ActiveLearningStatusResponse,
        HealthResponse,
        MetricsResponse,
        PredictRequest,
        PredictResponse,
        RetrainRequest,
        RetrainResponse,
        SaveRequest,
        SaveResponse,
        StatsResponse,
    )
    from storage import DatasetRepository


def _configure_logging(settings: Settings) -> logging.Logger:
    settings.ensure_dirs()
    log_file = settings.logs_dir / "inference.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger("pencap.api")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Application factory enabling clean dependency injection and testing."""
    cfg = settings or get_settings()
    logger = _configure_logging(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        pipeline = DefectDetectionPipeline(cfg)
        pipeline.warmup(runs=3)
        repository = DatasetRepository(cfg)
        al_manager = ActiveLearningManager(cfg, repository)

        application.state.settings = cfg
        application.state.pipeline = pipeline
        application.state.repository = repository
        application.state.active_learning = al_manager
        application.state.logger = logger
        logger.info("PenCap AI backend initialized (backend=%s)", pipeline.backend.name)
        yield

    application = FastAPI(
        title="PenCap AI · Defect Detector API",
        version="2.0.0",
        description="High-throughput FastAPI backend for real-time manufacturing defect detection.",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_pipeline(request: Request) -> DefectDetectionPipeline:
        return request.app.state.pipeline

    def get_repository(request: Request) -> DatasetRepository:
        return request.app.state.repository

    def get_al_manager(request: Request) -> ActiveLearningManager:
        return request.app.state.active_learning

    @application.get("/health", response_model=HealthResponse)
    def health(pipeline: DefectDetectionPipeline = Depends(get_pipeline)):
        return HealthResponse(
            status="ok",
            model_loaded=not pipeline.backend.is_mock,
            backend=pipeline.backend.name,
            yolo_available=YOLO_AVAILABLE,
            onnx_available=ONNX_AVAILABLE,
            target_fps=cfg.target_fps,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @application.post("/predict", response_model=PredictResponse)
    def predict(
        req: PredictRequest,
        pipeline: DefectDetectionPipeline = Depends(get_pipeline),
    ):
        try:
            res = pipeline.predict_base64(req.image, conf_threshold=req.conf_threshold)
            return PredictResponse(
                class_id=res.class_id,
                label=res.label,
                confidence=res.confidence,
                bbox=res.bbox,
                bbox_pixel=res.bbox_pixel,
                mock=res.mock,
                inference_ms=res.inference_ms,
                fps=res.fps,
                uncertain=res.uncertain,
                message=res.message,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Inference failure")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/save", response_model=SaveResponse)
    def save(
        req: SaveRequest,
        repository: DatasetRepository = Depends(get_repository),
        al_manager: ActiveLearningManager = Depends(get_al_manager),
    ):
        try:
            img_rgb = decode_base64_image(req.image)
            filename, total = repository.save_sample(
                img_rgb=img_rgb,
                class_id=req.class_id,
                bbox=req.bbox,
                image_id=req.image_id,
                was_corrected=req.was_corrected,
                predicted_conf=req.predicted_conf,
            )
            queued = al_manager.should_queue_sample(
                was_corrected=req.was_corrected,
                predicted_conf=req.predicted_conf,
            )
            if queued:
                reason = "human_corrected" if req.was_corrected else "low_confidence"
                al_manager.record_queued_sample(filename, reason)
            return SaveResponse(
                status="saved",
                image_id=filename,
                queued_for_retrain=queued,
                total_saved=total,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Save failure")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.get("/stats", response_model=StatsResponse)
    def stats(repository: DatasetRepository = Depends(get_repository)):
        return StatsResponse(**repository.get_stats())

    @application.get("/metrics", response_model=MetricsResponse)
    def metrics(pipeline: DefectDetectionPipeline = Depends(get_pipeline)):
        return MetricsResponse(**pipeline.get_metrics())

    @application.get("/active-learning", response_model=ActiveLearningStatusResponse)
    def active_learning_status(
        al_manager: ActiveLearningManager = Depends(get_al_manager),
    ):
        return ActiveLearningStatusResponse(**al_manager.get_status())

    @application.post("/retrain", response_model=RetrainResponse)
    def retrain(
        req: RetrainRequest = RetrainRequest(),
        al_manager: ActiveLearningManager = Depends(get_al_manager),
        pipeline: DefectDetectionPipeline = Depends(get_pipeline),
    ):
        result = al_manager.retrain(
            epochs=req.epochs,
            imgsz=req.imgsz,
            export_onnx=req.export_onnx,
            force=req.force,
            pipeline=pipeline,
        )
        return RetrainResponse(**result)

    return application


app = create_app()
