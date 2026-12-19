import json
import os

import pytest

pytest.importorskip("flask")
pytest.importorskip("flask_limiter")
pytest.importorskip("unique_names_generator")
pytest.importorskip("torch")

from frontend.app import app  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_2019 = os.path.join(
    REPO_ROOT, "2019-boulder_classifier-lr_0.001-epochs_76-hs_512-mae_0.244-acc_84.04.pth"
)


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_index_renders_default_version(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Moonboard 2019" in resp.data


def test_index_accepts_version(client):
    resp = client.get("/2017")
    assert resp.status_code == 200
    assert b"Moonboard 2017" in resp.data


def test_generate_returns_boulder_payload(client):
    resp = client.get("/generate", query_string={"span": 170, "version": "2019"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is None
    assert data["boulder"]
    assert data["score"].endswith("%")
    assert isinstance(data["similar"], list)


def test_generate_accepts_hold_types(client):
    resp = client.get("/generate", query_string={"span": 170, "hold_types": "jug", "version": "2019"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is None


def test_similar_boulders_endpoint(client):
    resp = client.post("/similar-boulders/", json={"boulder": ["A1", "A2", "A3"]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is None
    assert isinstance(data["similar"], list)


def test_similar_boulders_missing_boulder(client):
    resp = client.post("/similar-boulders/", json={})
    assert resp.status_code == 400


def test_generate_name(client):
    resp = client.get("/generate-name")
    assert resp.status_code == 200
    assert resp.get_json()["name"]


def test_get_beta_endpoint(client):
    resp = client.get("/get-beta/", query_string={"boulder": json.dumps(["A1", "A2", "A3"])})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is None
    assert isinstance(data["betas"], list)


@pytest.mark.skipif(not os.path.exists(MODEL_2019), reason="trained model not available")
def test_predict_grade_endpoint(client):
    resp = client.post("/predict-grade/", json={"boulder": ["A1", "A2", "A3"]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is None
    assert isinstance(data["simple_pred"], dict)
    assert isinstance(data["complex_pred"], dict)


def test_index_renders_tb2(client):
    resp = client.get("/tb2")
    assert resp.status_code == 200
    assert b"Tension Board 2" in resp.data


def test_generate_tb2_full_grid(client):
    resp = client.get("/generate", query_string={"span": 170, "version": "tb2"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is None
    assert data["boulder"]
    # tb2 has no dataset yet: no similar boulders, score 0
    assert data["similar"] == []
    assert data["score"] == "0.00%"


def test_get_beta_tb2_graceful(client):
    resp = client.get("/get-beta/tb2", query_string={"boulder": json.dumps(["A1", "A2", "A3"])})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["betas"] == []
    assert data["error"] is not None


def test_predict_grade_tb2_graceful(client):
    resp = client.post("/predict-grade/tb2", json={"boulder": ["A1", "A2", "A3"]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["error"] is not None