from fastapi.testclient import TestClient
from src.pipeline import map_icd9
from app.main import app


def test_icd9_grouping():
    assert map_icd9("250.02") == "Diabetes"
    assert map_icd9("428") == "Circulatory"
    assert map_icd9("V45") == "External_Supp"


def test_api_health_and_predict():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    payload = {
        "features": {
            "age": "[70-80)",
            "time_in_hospital": 5,
            "number_inpatient": 2,
            "number_emergency": 1,
            "number_outpatient": 0,
            "diag_1": "428",
            "diag_2": "250.01",
            "diag_3": "401",
        }
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["readmission_30d_probability"] <= 1.0
    assert isinstance(body["high_risk"], bool)