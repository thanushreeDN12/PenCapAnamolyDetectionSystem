"""Active-learning sample selection, dataset preparation, and retraining loop."""

from __future__ import annotations

import json
import logging
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    from .config import Settings
    from .pipeline import DefectDetectionPipeline
    from .storage import DatasetRepository
except ImportError:
    from config import Settings
    from pipeline import DefectDetectionPipeline
    from storage import DatasetRepository

logger = logging.getLogger(__name__)


class ActiveLearningManager:
    """Manages uncertainty/correction sampling and incremental YOLO retraining."""

    def __init__(self, settings: Settings, repository: DatasetRepository) -> None:
        self.settings = settings
        self.repository = repository

    @property
    def queue_log_path(self) -> Path:
        return self.settings.logs_dir / "active_learning_queue.jsonl"

    @property
    def history_log_path(self) -> Path:
        return self.settings.logs_dir / "retrain_history.jsonl"

    def should_queue_sample(
        self, was_corrected: bool, predicted_conf: Optional[float]
    ) -> bool:
        """Select human-corrected or low-confidence samples for active learning."""
        if was_corrected:
            return True
        if predicted_conf is None:
            return False
        return (
            self.settings.uncertainty_low
            <= predicted_conf
            < self.settings.uncertainty_high
        )

    def record_queued_sample(self, image_id: str, reason: str) -> None:
        entry = {
            "image_id": image_id,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self.queue_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _read_jsonl(self, path: Path) -> List[Dict[str, object]]:
        if not path.exists():
            return []
        rows: List[Dict[str, object]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def get_status(self) -> Dict[str, object]:
        pairs = self.repository.list_labeled_pairs()
        queue_rows = self._read_jsonl(self.queue_log_path)
        history_rows = self._read_jsonl(self.history_log_path)
        last_ts = history_rows[-1]["timestamp"] if history_rows else None
        queued_count = len(queue_rows)
        return {
            "total_labeled_samples": len(pairs),
            "queued_samples": queued_count,
            "min_samples_for_retrain": self.settings.retrain_min_samples,
            "ready_for_retrain": queued_count >= self.settings.retrain_min_samples,
            "last_retrain_timestamp": last_ts,
            "retrain_count": len(history_rows),
        }

    def prepare_yolo_dataset(
        self, val_split: float = 0.2, seed: int = 42
    ) -> Tuple[int, int, Path]:
        """Split labeled pairs into YOLO train/val directories and emit data.yaml."""
        pairs = self.repository.list_labeled_pairs()
        if not pairs:
            raise ValueError("No labeled samples available for dataset preparation")

        rng = random.Random(seed)
        shuffled = list(pairs)
        rng.shuffle(shuffled)

        val_count = max(1, int(round(len(shuffled) * val_split))) if len(shuffled) > 1 else 0
        val_pairs = shuffled[:val_count]
        train_pairs = shuffled[val_count:] if val_count < len(shuffled) else shuffled

        for split_name, split_pairs in (("train", train_pairs), ("val", val_pairs)):
            img_dir = self.settings.dataset_dir / split_name / "images"
            lbl_dir = self.settings.dataset_dir / split_name / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for img_p, lbl_p in split_pairs:
                shutil.copy2(img_p, img_dir / img_p.name)
                shutil.copy2(lbl_p, lbl_dir / lbl_p.name)

        data_yaml = self.settings.dataset_dir / "data.yaml"
        names_list = [
            self.settings.classes[i] for i in sorted(self.settings.classes.keys())
        ]
        yaml_content = (
            f"path: {self.settings.dataset_dir.resolve().as_posix()}\n"
            f"train: train/images\n"
            f"val: {'val/images' if val_pairs else 'train/images'}\n"
            f"nc: {len(names_list)}\n"
            f"names: {json.dumps(names_list)}\n"
        )
        data_yaml.write_text(yaml_content, encoding="utf-8")
        return len(train_pairs), len(val_pairs), data_yaml

    def retrain(
        self,
        epochs: int = 10,
        imgsz: int = 640,
        export_onnx: bool = True,
        force: bool = False,
        pipeline: Optional[DefectDetectionPipeline] = None,
    ) -> Dict[str, object]:
        """Execute active-learning dataset prep, fine-tuning, ONNX export, and hot-reload."""
        status = self.get_status()
        if not force and not status["ready_for_retrain"]:
            return {
                "status": "skipped",
                "message": (
                    f"Insufficient queued samples ({status['queued_samples']}/"
                    f"{status['min_samples_for_retrain']}). Pass force=true to override."
                ),
                "train_samples": 0,
                "val_samples": 0,
            }

        pairs = self.repository.list_labeled_pairs()
        if not pairs:
            return {
                "status": "skipped",
                "message": "No labeled samples found in dataset.",
                "train_samples": 0,
                "val_samples": 0,
            }

        train_n, val_n, data_yaml = self.prepare_yolo_dataset()

        if not YOLO_AVAILABLE or not self.settings.model_path.exists():
            return {
                "status": "prepared_only",
                "message": (
                    "YOLO dataset prepared, but base weights or ultralytics are unavailable "
                    f"at {self.settings.model_path}."
                ),
                "train_samples": train_n,
                "val_samples": val_n,
                "data_yaml": str(data_yaml),
            }

        model = YOLO(str(self.settings.model_path))
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            project=str(self.settings.model_path.parent.parent.parent),
            name=self.settings.model_path.parent.parent.name,
            exist_ok=True,
        )

        onnx_out: Optional[str] = None
        if export_onnx:
            exported = model.export(format="onnx", imgsz=imgsz, simplify=True)
            onnx_out = str(exported)

        history_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "train_samples": train_n,
            "val_samples": val_n,
            "epochs": epochs,
            "weights_path": str(self.settings.model_path),
            "onnx_path": onnx_out,
        }
        with self.history_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(history_entry) + "\n")

        if self.queue_log_path.exists():
            self.queue_log_path.unlink()

        if pipeline is not None:
            pipeline.reload_model()

        return {
            "status": "completed",
            "message": "Active-learning retraining completed and model reloaded.",
            "train_samples": train_n,
            "val_samples": val_n,
            "data_yaml": str(data_yaml),
            "weights_path": str(self.settings.model_path),
            "onnx_path": onnx_out,
        }
