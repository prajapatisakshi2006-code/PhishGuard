from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend import db
from backend.main import app
from backend.url_analysis import extract_urls, inspect_url


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.sqlite3")
    with TestClient(app) as test_client:
        yield test_client


def insert_analysis() -> int:
    result = {"evidence": [{"description": "Test record for persistence coverage"}], "urls": []}
    with db.connection() as conn:
        cur = conn.execute(
            "INSERT INTO analyses(created_at,sender,recipient,subject,body_sha256,verdict,confidence,severity,model_name,result_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (db.utc_now(), "analyst@example.org", "team@example.org", "Test message", "0" * 64,
             "Needs Review", 0.58, "Medium", "Test fixture", json.dumps(result)),
        )
        return int(cur.lastrowid)


def test_health_reports_trained_model_and_metrics(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    health = response.json()
    assert health["model_status"] == "Ready"
    assert health["dataset_rows_used"] > 0

    performance_response = client.get("/api/model/performance")
    assert performance_response.status_code == 200
    performance = performance_response.json()
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0 <= performance[metric] <= 1
    assert performance["dataset_rows_used"] == health["dataset_rows_used"]
    assert performance["confusion_matrix"]["matrix"]

    explainability_response = client.get("/api/model/explainability")
    assert explainability_response.status_code == 200
    assert explainability_response.json()["feature_importance"]


def test_email_validation_and_model_prediction(client):
    assert client.post("/api/analyze", json={"body": ""}).status_code == 422
    assert client.post("/api/analyze", json={"sender": "not-an-email", "body": "hello"}).status_code == 422
    response = client.post("/api/analyze", json={
        "sender": "sender@example.org",
        "recipient": "recipient@example.org",
        "subject": "A real request",
        "body": "Please review this message.",
    })
    assert response.status_code == 200
    result = response.json()
    assert result["model_prediction"] in {"Phishing Email", "Safe Email"}
    assert result["verdict"] in {"Phishing Email", "Safe Email", "Needs Review"}
    assert 0 <= result["confidence"] <= 1
    assert isinstance(result["evidence"], list) and result["evidence"]
    assert all(item.get("description") for item in result["evidence"])
    assert client.get("/api/history").json()["total"] == 1


def test_eml_upload_validation(client):
    response = client.post("/api/analyze", files={"file": ("not.txt", b"Subject: hello\n\nbody", "text/plain")})
    assert response.status_code == 415
    response = client.post("/api/analyze", files={"file": ("empty.eml", b"\n\n", "message/rfc822")})
    assert response.status_code == 422


def test_history_investigation_update_and_report_use_database(client):
    analysis_id = insert_analysis()
    create = client.post("/api/investigations", json={"analysis_id": analysis_id, "title": "Review suspicious request"})
    assert create.status_code == 201
    investigation_id = create.json()["id"]
    items = client.get("/api/investigations").json()["items"]
    assert len(items) == 1 and items[0]["id"] == investigation_id
    assert items[0]["evidence"][0]["description"] == "Test record for persistence coverage"
    update = client.patch(f"/api/investigations/{investigation_id}", json={"status": "In Progress", "analyst": "Reviewer", "analyst_confirmed": True})
    assert update.status_code == 200
    assert update.json()["analyst_confirmed"] is True
    assert client.patch(f"/api/investigations/{investigation_id}", json={"status": "unknown"}).status_code == 422
    assert client.get("/api/history").json()["total"] == 1
    pdf = client.get("/api/reports/security-summary-30d/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert client.get("/api/reports/no-such-report/pdf").status_code == 404


def test_url_inspection_is_structural_and_never_fetches():
    urls = extract_urls("See https://192.0.2.1/login and https://bit.ly/example.")
    assert urls == ["https://192.0.2.1/login", "https://bit.ly/example"]
    result = inspect_url(urls[0])
    assert result["is_ip_address"] is True
    assert "Hostname is an IP address" in result["indicators"]
    short = inspect_url(urls[1])
    assert short["is_shortener"] is True
    assert short["https"] is True


def test_url_api_validation_and_health_paths(client):
    response = client.get("/api/url-analysis", params={"url": "https://192.0.2.1/login"})
    assert response.status_code == 200
    assert response.json()["is_ip_address"] is True
    assert client.get("/api/url-analysis", params={"url": "http://"}).status_code == 422
    assert client.get("/api/metrics?range=bad").status_code == 422
    metrics = client.get("/api/metrics?range=7d")
    assert metrics.status_code == 200
    assert metrics.json()["total_emails_analyzed"] == 0


def test_frontend_and_api_are_served_from_same_origin(client):
    frontend = client.get("/")
    assert frontend.status_code == 200
    assert 'id="content"' in frontend.text
    assert client.get("/styles.css").status_code == 200
    assert client.get("/app.js").status_code == 200
    assert client.get("/api/health").json()["database"] == "Connected"

