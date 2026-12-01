"""Dataset storage repository for labeled frames and active-learning logs."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    from .config import Settings
except ImportError:
    from config import Settings


class DatasetRepository:
    """Persists labeled images, YOLO annotations, and audit logs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_dirs()

    @property
    def labels_log_path(self) -> Path:
        return self.settings.logs_dir / "saved_labels.jsonl"

    def save_sample(
        self,
        img_rgb: np.ndarray,
        class_id: int,
        bbox: Optional[List[float]] = None,
        image_id: Optional[str] = None,
        was_corrected: bool = False,
        predicted_conf: Optional[float] = None,
    ) -> Tuple[str, int]:
        """Save image, YOLO label file, and JSONL metadata record."""
        uid = image_id or str(uuid.uuid4())[:8]
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"img_{ts}_{uid}"

        img_path = self.settings.images_dir / f"{filename}.png"
        Image.fromarray(img_rgb).save(str(img_path))

        norm_bbox = bbox if bbox and len(bbox) == 4 else [0.5, 0.5, 1.0, 1.0]
        lbl_path = self.settings.labels_dir / f"{filename}.txt"
        lbl_path.write_text(
            f"{class_id} {' '.join(f'{v:.6f}' for v in norm_bbox)}\n",
            encoding="utf-8",
        )

        record = {
            "image_id": filename,
            "class_id": class_id,
            "label": self.settings.classes.get(class_id, "UNKNOWN"),
            "bbox": norm_bbox,
            "was_corrected": was_corrected,
            "predicted_conf": predicted_conf,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self.labels_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        total = len(list(self.settings.images_dir.glob("*.png")))
        return filename, total

    def get_stats(self) -> Dict[str, object]:
        images = list(self.settings.images_dir.glob("*.png"))
        capped = 0
        uncapped = 0
        for lbl in self.settings.labels_dir.glob("*.txt"):
            content = lbl.read_text(encoding="utf-8").strip()
            if content.startswith("1"):
                capped += 1
            elif content.startswith("0"):
                uncapped += 1
        return {
            "total_saved": len(images),
            "capped": capped,
            "uncapped": uncapped,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def list_labeled_pairs(self) -> List[Tuple[Path, Path]]:
        """Return matched (image_path, label_path) pairs available for training."""
        pairs: List[Tuple[Path, Path]] = []
        for img_path in sorted(self.settings.images_dir.glob("*.png")):
            lbl_path = self.settings.labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))
        return pairs
