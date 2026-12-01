"""API integration tests for FastAPI endpoints (/health, /predict, /save, /stats, /metrics, /retrain)."""

from __future__ import annotations

from backend.tests.conftest import FakeDetectionBackend


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["backend"] == "mock"
    assert data["target_fps"] == 38.0


def test_predict_endpoint_with_fake_backend(client, sample_b64):
    client.app.state.pipeline.backend = FakeDetectionBackend(
        output=(1, 0.92, [50.0, 50.0, 250.0, 250.0])
    )
    res = client.post("/predict", json={"image": sample_b64, "conf_threshold": 0.25})
    assert res.status_code == 200
    data = res.json()
    assert data["class_id"] == 1
    assert data["label"] == "CAPPED"
    assert data["confidence"] == 0.92
    assert data["mock"] is False
    assert len(data["bbox"]) == 4


def test_predict_rejects_invalid_base64(client):
    res = client.post("/predict", json={"image": "invalid@@@base64", "conf_threshold": 0.25})
    assert res.status_code == 400


def test_predict_rejects_empty_image(client):
    res = client.post("/predict", json={"image": "   ", "conf_threshold": 0.25})
    assert res.status_code == 422


def test_save_stats_and_active_learning_flow(client, sample_b64):
    for idx in range(3):
        res = client.post(
            "/save",
            json={
                "image": sample_b64,
                "class_id": idx % 2,
                "bbox": [0.5, 0.5, 0.4, 0.4],
                "image_id": f"frame_{idx}",
                "was_corrected": True,
                "predicted_conf": 0.42,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "saved"
        assert body["queued_for_retrain"] is True

    stats = client.get("/stats").json()
    assert stats["total_saved"] == 3
    assert stats["capped"] == 1
    assert stats["uncapped"] == 2

    al_status = client.get("/active-learning").json()
    assert al_status["queued_samples"] == 3
    assert al_status["ready_for_retrain"] is True

    retrain_res = client.post("/retrain", json={"epochs": 5, "force": False})
    assert retrain_res.status_code == 200
    assert retrain_res.json()["status"] == "prepared_only"


def test_save_rejects_invalid_class_id(client, sample_b64):
    res = client.post(
        "/save",
        json={"image": sample_b64, "class_id": 99, "bbox": [0.5, 0.5, 0.4, 0.4]},
    )
    assert res.status_code == 422


def test_metrics_endpoint(client, sample_b64):
    client.post("/predict", json={"image": sample_b64})
    res = client.get("/metrics")
    assert res.status_code == 200
    data = res.json()
    assert data["total_frames"] >= 1
    assert "current_fps" in data
    assert "p95_latency_ms" in data
