"""Unit tests for DatasetRepository and ActiveLearningManager."""

from __future__ import annotations

import json

import numpy as np

from backend.active_learning import ActiveLearningManager
from backend.storage import DatasetRepository


def test_save_sample_and_stats(temp_settings):
    repo = DatasetRepository(temp_settings)
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    id1, total1 = repo.save_sample(img, class_id=1, bbox=[0.5, 0.5, 0.4, 0.4], image_id="a1")
    id2, total2 = repo.save_sample(img, class_id=0, bbox=[0.2, 0.3, 0.1, 0.2], image_id="b2")

    assert total1 == 1
    assert total2 == 2
    assert (temp_settings.images_dir / f"{id1}.png").exists()
    assert (temp_settings.labels_dir / f"{id2}.txt").exists()

    stats = repo.get_stats()
    assert stats["total_saved"] == 2
    assert stats["capped"] == 1
    assert stats["uncapped"] == 1


def test_active_learning_queue_and_dataset_prep(temp_settings):
    repo = DatasetRepository(temp_settings)
    al = ActiveLearningManager(temp_settings, repo)

    assert al.should_queue_sample(was_corrected=True, predicted_conf=0.95) is True
    assert al.should_queue_sample(was_corrected=False, predicted_conf=0.45) is True
    assert al.should_queue_sample(was_corrected=False, predicted_conf=0.92) is False

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(4):
        fid, _ = repo.save_sample(img, class_id=i % 2, bbox=[0.5, 0.5, 0.3, 0.3], image_id=f"s{i}")
        al.record_queued_sample(fid, "human_corrected")

    status = al.get_status()
    assert status["total_labeled_samples"] == 4
    assert status["queued_samples"] == 4
    assert status["ready_for_retrain"] is True

    res = al.retrain(force=False)
    assert res["status"] == "prepared_only"
    assert res["train_samples"] + res["val_samples"] == 4
    data_yaml = temp_settings.dataset_dir / "data.yaml"
    assert data_yaml.exists()
    content = data_yaml.read_text(encoding="utf-8")
    assert "nc: 2" in content
    assert json.dumps(["UNCAPPED", "CAPPED"]) in content
