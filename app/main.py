"""
app/main.py
-----------
Read-only API over the saved results of one `scripts/refresh.py` run.
It computes nothing at request time: every response is a saved file or a slice of one.

Run
---
    uvicorn app.main:app --reload
"""

import csv
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
VERSION = "2.0.0"

app = FastAPI(
    title="Volatility Intelligence Platform",
    version=VERSION,
    description="Walk-forward volatility forecasts for the Nifty 50 (HAR-RV, GARCH, causal HMM regimes) "
    "and a volatility-targeting overlay backtest. Results come from the last refresh run.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def _path(name: str) -> Path:
    return RES / name


def _json(name: str) -> dict:
    """Load a JSON artifact from RES or raise HTTP 503 if missing."""
    path = _path(name)
    if not path.exists():
        raise HTTPException(status_code=503, detail="%s not found. Run `python scripts/refresh.py`." % name)
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/")
def root() -> dict:
    """Return service metadata, last run timestamp, data range, and available endpoints."""
    manifest = _json("run_manifest.json")
    return {
        "service": "volatility-intelligence-platform",
        "version": VERSION,
        "run_utc": manifest["run_utc"],
        "data_range": [manifest["data_report"]["first_date"], manifest["data_report"]["last_date"]],
        "endpoints": ["/health", "/forecast/latest", "/evaluation", "/backtest", "/history", "/manifest", "/docs"],
    }


@app.get("/forecast/latest")
def forecast_latest() -> dict:
    """Return the latest horizon volatility forecast and regime probability snapshot."""
    payload = _json("latest.json")
    manifest = _json("run_manifest.json")
    payload["run_utc"] = manifest["run_utc"]
    payload["note"] = "Forecast of mean daily volatility over the next %d sessions after as_of. Not investment advice." % payload["horizon_sessions"]
    return payload


@app.get("/evaluation")
def evaluation() -> dict:
    """Return walk-forward model comparison metrics and Diebold-Mariano test results."""
    return _json("forecast_eval.json")


@app.get("/backtest")
def backtest() -> dict:
    """Return volatility-targeting overlay backtest metrics and bootstrap CIs."""
    return _json("overlay_backtest.json")


@app.get("/manifest")
def manifest() -> dict:
    """Return provenance metadata for the latest refresh run."""
    return _json("run_manifest.json")


@app.get("/history")
def history(last_n: int = Query(250, ge=1, le=2000)) -> list:
    """Return the most recent `last_n` rows from the saved forecast history CSV."""
    path = _path("forecast_history.csv")
    if not path.exists():
        raise HTTPException(status_code=503, detail="forecast_history.csv not found. Run `python scripts/refresh.py`.")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [{col: (val if col == "date" else float(val)) for col, val in row.items()} for row in rows[-last_n:]]
