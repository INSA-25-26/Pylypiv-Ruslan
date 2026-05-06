import pytest
from fastapi.testclient import TestClient

from credit_predictor.endpoint import app
from credit_predictor.config import PIPELINE_VERSION
from credit_predictor.train_pipeline import run_training
from credit_predictor.data_manager import load_pipeline

from pathlib import Path

PIPELINE_PATH = Path(__file__).parent.parent / "src" / "credit_predictor" / "model" / "pipeline.joblib"

@pytest.fixture(scope="module", autouse=True)
def setup_module():
    if not PIPELINE_PATH.exists():
        run_training()

client = TestClient(app)

TEST_REQUEST_1 = {
    "jsonrpc": "2.0",
    "method": "pipeline/predict",
    "params": {
        "data": [
            {
                "age": 35,
                "job": "admin.",
                "marital": "married",
                "education": "high.school",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "may",
                "day_of_week": "mon",
                "campaign": 2,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp_var_rate": 1.1,
                "cons_price_idx": 93.994,
                "cons_conf_idx": -36.4,
                "euribor3m": 4.857,
                "nr_employed": 5191.0,
            }
        ]
    },
    "id": 1,
}

def test_info():
    responce = client.get("/")
    assert responce.status_code == 200
    data = responce.json()
    assert data["status"]== "ok"
    assert data["pipeline_version"] == PIPELINE_VERSION

def test_rpc_predict():
    responce = client.post("/api/v2/rpc", json=TEST_REQUEST_1)
    assert responce.status_code == 200

    data = responce.json()
    assert "result" in data
    assert len(data["result"]["predictions"]) ==1
    assert data["result"]["predictions"][0]["label"] in [0,1]
    assert data["result"]["pipeline"] == PIPELINE_VERSION


def test_rpc_predict_multiple():

    request = {
        "jsonrpc": "2.0",
        "method": "pipeline/predict",
        "params": {
            "data" :[
                TEST_REQUEST_1["params"]["data"][0],
                TEST_REQUEST_1["params"]["data"][0],
            ]
        },
        "id": 2,
    }
    responce = client.post("/api/v2/rpc", json=request)
    assert responce.status_code == 200
    assert len(responce.json()["result"]["predictions"]) ==2

def test_rpc_predict_has_proba():

    responce = client.post("/api/v2/rpc", json=TEST_REQUEST_1)
    pred = responce.json()["result"]["predictions"][0]
    assert pred["proba"] is not None

def test_rpc_invalid_input():
    request = {
        "jsonrpc": "2.0",
        "method": "pipeline/predict",
        "params": {
            "data": [
                {"age": None, "job": "admin."}
            ]
        },
        "id": 3,
    }
    response = client.post("/api/v2/rpc", json=request)
    assert response.status_code == 422