import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ONLINE"
    assert "har_model_type" in data

def test_experiments_list():
    response = client.get("/api/experiments/list")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) >= 2
    exp_ids = [e["id"] for e in data]
    assert "BAS_EXP_01" in exp_ids
    assert "NOTEBOOK_EXP_01" in exp_ids

def test_experiment_state():
    response = client.get("/api/experiments/state")
    assert response.status_code == 200
    data = response.json()
    assert "current_step_id" in data
    assert "status" in data

def test_model_status():
    response = client.get("/api/model/status")
    assert response.status_code == 200
    data = response.json()
    assert "model_type" in data
    assert "supported_activities" in data
    assert len(data["supported_activities"]) > 0

def test_demo_override_and_reset():
    resp_reset = client.post("/api/experiments/reset")
    assert resp_reset.status_code == 200
    assert resp_reset.json()["status"] == "SUCCESS"
