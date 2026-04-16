"""Integration tests — uses real models via TestClient."""
from tests.conftest import NORMAL_TX, FRAUD_TX, CASH_OUT_FRAUD_TX


# ── /health ────────────────────────────────────────────────────────────────
def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    assert 0 < data["threshold"] < 1
    assert "redis" in data
    assert "mongodb" in data


# ── /predict happy paths ───────────────────────────────────────────────────
def test_predict_normal(client):
    resp = client.post("/predict", json=NORMAL_TX)
    assert resp.status_code == 200
    data = resp.json()
    assert "is_fraud" in data
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert data["latency_ms"] > 0


def test_predict_fraud(client):
    resp = client.post("/predict", json=FRAUD_TX)
    assert resp.status_code == 200
    assert resp.json()["fraud_probability"] > 0.5


def test_predict_cash_out_fraud(client):
    resp = client.post("/predict", json=CASH_OUT_FRAUD_TX)
    assert resp.status_code == 200
    assert resp.json()["fraud_probability"] > 0.5


# ── /predict validation errors ─────────────────────────────────────────────
def test_predict_negative_amount(client):
    assert client.post("/predict", json={**NORMAL_TX, "amount": -100}).status_code == 422

def test_predict_zero_amount(client):
    assert client.post("/predict", json={**NORMAL_TX, "amount": 0}).status_code == 422

def test_predict_invalid_type(client):
    assert client.post("/predict", json={**NORMAL_TX, "type": "WIRE"}).status_code == 422

def test_predict_missing_field(client):
    bad = {k: v for k, v in NORMAL_TX.items() if k != "amount"}
    assert client.post("/predict", json=bad).status_code == 422

def test_all_types_accepted(client):
    for tx_type in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
        resp = client.post("/predict", json={**NORMAL_TX, "type": tx_type})
        assert resp.status_code == 200


# ── /predict/batch ─────────────────────────────────────────────────────────
def test_batch_basic(client):
    resp = client.post("/predict/batch", json={"transactions": [NORMAL_TX, FRAUD_TX]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert len(data["predictions"]) == 2

def test_batch_too_large(client):
    assert client.post("/predict/batch",
        json={"transactions": [NORMAL_TX] * 1001}).status_code == 422

def test_batch_empty(client):
    assert client.post("/predict/batch",
        json={"transactions": []}).status_code == 422


# ── /metrics ───────────────────────────────────────────────────────────────
def test_metrics_prometheus_format(client):
    client.post("/predict", json=NORMAL_TX)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"fraud_requests_total" in resp.content
    assert b"prediction_latency_ms" in resp.content


# ── Score consistency ──────────────────────────────────────────────────────
def test_ensemble_score_consistency(client):
    data = client.post("/predict", json=FRAUD_TX).json()
    expected = round(0.7 * data["xgb_score"] + 0.3 * data["if_score"], 4)
    assert abs(data["ensemble_score"] - expected) < 0.01
