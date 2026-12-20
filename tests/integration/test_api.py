"""API integration tests: real FastAPI app + SQLite + in-memory cache + the small fixture model."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

SPORTS = {"title": "Coach praises striker", "text": "The striker scored the winning goal in the cup final as the "
                                                   "league season ended for the players."}
BUSINESS = {"text": "Investors bought shares after quarterly profit and revenue beat the market and earnings rose."}


@pytest.fixture(scope="module")
def client(model_file, tmp_path_factory, monkeypatch_module):
    db = tmp_path_factory.mktemp("db") / "api.db"
    monkeypatch_module.setenv("DATABASE_URL", f"sqlite:///{db}")
    monkeypatch_module.setenv("MODEL_DIR", str(model_file))
    monkeypatch_module.setenv("MLFLOW_TRACKING_URI", "")
    monkeypatch_module.setenv("REDIS_URL", "")
    monkeypatch_module.setenv("ADMIN_TOKEN", "test-token")
    from classops.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["database"]


def test_predict_schema_and_routing(client):
    r = client.post("/predict", json=SPORTS)
    assert r.status_code == 200
    b = r.json()
    assert b["channel"] == "Sports"
    assert set(b["probabilities"]) == {"World", "Sports", "Business", "Sci/Tech"}
    assert abs(sum(b["probabilities"].values()) - 1) < 1e-3
    assert b["decision"] in {"auto", "flag", "review", "ood"}
    if b["decision"] in ("auto", "flag"):
        assert "Marketing & Thương hiệu" in b["departments"]
    assert b["model_version"] == "local" and b["id"]


def test_predict_with_explanation(client):
    b = client.post("/predict?explain=true", json=BUSINESS).json()
    assert b["explanation"]["lime"]["weights"]
    assert len(b["explanation"]["neighbours"]) == 3


def test_cache_hit_on_repeat(client):
    client.post("/predict", json=BUSINESS)
    assert client.post("/predict", json=BUSINESS).json()["cached"] is True


@pytest.mark.parametrize("payload", [{"text": "   "}, {"text": "short"}, {}, {"text": "x" * 6000}])
def test_validation_errors(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_and_limits(client):
    r = client.post("/predict/batch", json={"items": [SPORTS, BUSINESS] * 5})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 10 and sum(r.json()["summary"].values()) == 10
    too_many = {"items": [BUSINESS] * 1001}
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_feedback_queue_label_loop(client):
    pid = client.post("/predict", json={"text": "Microsoft shares rose after the software maker reported profit."}).json()["id"]
    r = client.post("/feedback", json={"prediction_id": pid, "kind": "correct", "label": "Sci/Tech", "user_id": "u1"})
    assert r.status_code == 200 and r.json()["queued_for_review"]
    queue = client.get("/labeling/queue").json()["items"]
    assert queue[0]["id"] == pid and queue[0]["status"] == "disputed"  # disputed items come first
    lab = client.post(f"/labeling/{pid}", json={"label": "Sci/Tech", "reviewer": "chi-ha"})
    assert lab.status_code == 200 and lab.json()["labels_new"] >= 1
    assert pid not in [i["id"] for i in client.get("/labeling/queue").json()["items"]]


def test_feedback_errors(client):
    assert client.post("/feedback", json={"prediction_id": "nope", "kind": "confirm"}).status_code == 404
    pid = client.post("/predict", json=BUSINESS | {"text": BUSINESS["text"] + " again"}).json()["id"]
    assert client.post("/feedback", json={"prediction_id": pid, "kind": "correct"}).status_code == 422
    assert client.post("/feedback", json={"prediction_id": pid, "kind": "correct", "label": "Weather"}).status_code == 422


def test_pii_is_masked_in_storage(client):
    pid = client.post("/predict", json={"text": "Shares of the bank rose, contact ir@bank.com or 0903 123 456 for "
                                                "investor relations and quarterly earnings."}).json()["id"]
    from classops import store
    from classops.config import get_settings

    row = store.get_prediction(store.get_engine(get_settings().database_url), pid)
    assert "ir@bank.com" not in row["text_masked"] and "[EMAIL]" in row["text_masked"]
    assert "0903" not in row["text_masked"]


def test_admin_requires_token(client):
    assert client.post("/admin/promote").status_code == 401
    assert client.post("/admin/promote", headers={"X-Admin-Token": "test-token"}).status_code == 409  # no MLflow


def test_alert_webhook_and_metrics(client):
    payload = {"status": "firing", "alerts": [{"status": "firing", "labels": {"alertname": "DataDriftDetected",
                                                                             "severity": "warning"},
                                               "annotations": {"summary": "PSI 0.31 > 0.2"}}]}
    assert client.post("/alerts/webhook", json=payload).json() == {"received": 1}
    assert client.get("/alerts").json()["alerts"][0]["name"] == "DataDriftDetected"
    text = client.get("/metrics").text
    for name in ["classops_predictions_total", "classops_http_request_duration_seconds_bucket",
                 "classops_feedback_total", "classops_labeling_queue_size", "classops_alerts_received_total"]:
        assert name in text


def test_model_info_routing_and_openapi(client):
    info = client.get("/model/info").json()
    assert info["champion"]["version"] == "local" and info["registry"] == "local-file"
    assert set(client.get("/routing").json()["routing"]) == {"World", "Sports", "Business", "Sci/Tech"}
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/predict", "/predict/batch", "/feedback", "/labeling/queue", "/model/info", "/health"]:
        assert p in paths
