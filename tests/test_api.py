"""API tests against a small fixture results folder. Fixture values are synthetic and only test plumbing."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import main  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    (tmp_path / "run_manifest.json").write_text(json.dumps(
        {"run_utc": "2000-01-01T00:00:00Z", "data_report": {"first_date": "2000-01-03", "last_date": "2000-12-29"}}))
    (tmp_path / "latest.json").write_text(json.dumps(
        {"as_of": "2000-12-29", "horizon_sessions": 5, "har_vol_ann": 0.15, "regime": "low-vol"}))
    (tmp_path / "forecast_eval.json").write_text(json.dumps({"models": {"har": {"qlike": 0.3}}}))
    (tmp_path / "overlay_backtest.json").write_text(json.dumps({"buy_and_hold": {"sharpe": 0.3}}))
    rows = ["date,realized_next5_vol_ann,har_vol_ann"] + ["2000-01-%02d,0.1%d,0.2%d" % (i, i % 10, i % 10) for i in range(1, 29)]
    (tmp_path / "forecast_history.csv").write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(main, "RES", tmp_path)
    return TestClient(main.app)


def test_health_needs_no_results(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RES", tmp_path)          # empty folder
    assert TestClient(main.app).get("/health").json() == {"status": "ok"}


def test_root_reports_run_and_range(client):
    j = client.get("/").json()
    assert j["data_range"] == ["2000-01-03", "2000-12-29"] and j["run_utc"].startswith("2000")


def test_latest_adds_run_time_and_note(client):
    j = client.get("/forecast/latest").json()
    assert j["har_vol_ann"] == 0.15 and "run_utc" in j and "Not investment advice" in j["note"]


def test_evaluation_backtest_manifest_pass_through(client):
    assert client.get("/evaluation").json()["models"]["har"]["qlike"] == 0.3
    assert client.get("/backtest").json()["buy_and_hold"]["sharpe"] == 0.3
    assert "run_utc" in client.get("/manifest").json()


def test_history_slices_and_converts_numbers(client):
    rows = client.get("/history?last_n=5").json()
    assert len(rows) == 5 and rows[-1]["date"] == "2000-01-28" and isinstance(rows[0]["har_vol_ann"], float)


def test_history_validates_last_n(client):
    assert client.get("/history?last_n=0").status_code == 422
    assert client.get("/history?last_n=5000").status_code == 422


def test_missing_results_give_503_with_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RES", tmp_path)
    r = TestClient(main.app).get("/forecast/latest")
    assert r.status_code == 503 and "refresh.py" in r.json()["detail"]


def test_cors_allows_any_origin_for_get(client):
    r = client.get("/health", headers={"Origin": "https://example.com"})
    assert r.headers["access-control-allow-origin"] == "*"
