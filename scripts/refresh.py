"""One command to refresh everything: download, validate, evaluate, backtest, latest forecast.

    python scripts/refresh.py            # download latest data from Yahoo, then run
    python scripts/refresh.py --offline  # reuse data/nifty_ohlcv.csv as it is

Writes results/forecast_eval.json, results/overlay_backtest.json, results/latest.json and
results/run_manifest.json (data hash, date range, commit, environment) from this one run.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from data_checks import validate_ohlc  # noqa: E402
from forecast import latest_forecast  # noqa: E402

DATA = ROOT / "data" / "nifty_ohlcv.csv"
RES = ROOT / "results"


def main():
    """Download/load OHLC data, validate, run evaluations and backtest, and write manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    backup = DATA.read_bytes() if DATA.exists() else None
    if not args.offline:
        from data import fetch_nifty
        fetch_nifty(start="2014-01-01", cache=False)
    try:
        raw = pd.read_csv(DATA, index_col=0, parse_dates=True)
        df, report = validate_ohlc(raw)
    except Exception:
        if backup is not None:
            DATA.write_bytes(backup)
        raise
    df.to_csv(DATA)
    print("data:", report["first_date"], "->", report["last_date"], "rows", report["rows_out"],
          "bad bars dropped", report["bad_bars_dropped"])

    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_forecast_eval.py")], check=True, stdout=subprocess.DEVNULL)
    print("ok run_forecast_eval.py")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_overlay_backtest.py"), "--from-history"], check=True, stdout=subprocess.DEVNULL)
    print("ok run_overlay_backtest.py (reused forecast_history.csv)")

    RES.mkdir(exist_ok=True)
    latest = latest_forecast(df)
    (RES / "latest.json").write_text(json.dumps(latest, indent=2), encoding="utf-8")

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip() or None
    except OSError:
        commit = None
    manifest = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "offline": bool(args.offline),
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "data_report": report,
        "git_commit": commit,
        "env": {"platform": platform.platform(), "python": platform.python_version(),
                "numpy": np.__version__, "pandas": pd.__version__},
        "files": ["forecast_eval.json", "overlay_backtest.json", "latest.json"],
    }
    (RES / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(latest, indent=2))


main()
