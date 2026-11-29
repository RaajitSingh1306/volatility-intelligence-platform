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
    p = _path(name)
    if not p.exists():
        raise HTTPException(status_code=503, detail="%s not found. Run `python scripts/refresh.py`." % name)
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def root() -> dict:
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
    out = _json("latest.json")
    manifest = _json("run_manifest.json")
    out["run_utc"] = manifest["run_utc"]
    out["note"] = "Forecast of mean daily volatility over the next %d sessions after as_of. Not investment advice." % out["horizon_sessions"]
    return out


@app.get("/evaluation")
def evaluation() -> dict:
    return _json("forecast_eval.json")


@app.get("/backtest")
def backtest() -> dict:
    return _json("overlay_backtest.json")


@app.get("/manifest")
def manifest() -> dict:
    return _json("run_manifest.json")


@app.get("/history")
def history(last_n: int = Query(250, ge=1, le=2000)) -> list:
    p = _path("forecast_history.csv")
    if not p.exists():
        raise HTTPException(status_code=503, detail="forecast_history.csv not found. Run `python scripts/refresh.py`.")
    with p.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: (v if k == "date" else float(v)) for k, v in r.items()} for r in rows[-last_n:]]
