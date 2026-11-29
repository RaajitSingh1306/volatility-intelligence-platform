"""Walk-forward volatility forecast evaluation. Writes results/forecast_eval.json.

Run from project root:  python scripts/run_forecast_eval.py
"""
import json
import platform
import sys
from pathlib import Path

import arch
import hmmlearn
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forecast import H, MIN_TRAIN, REFIT_GARCH, REFIT_HAR, REFIT_HMM, qlike, summarize, walk_forward  # noqa: E402

SEED = 0
MODELS = ["rw", "ewma", "garch", "har", "har_regime"]

df = pd.read_csv(ROOT / "data" / "nifty_ohlcv.csv", index_col=0, parse_dates=True)
res, _ = walk_forward(df, seed=SEED)
summary = summarize(res)

by_year = {}
for yr, g in res.groupby(res.index.year):
    by_year[int(yr)] = {m: round(float(qlike(g["proxy"].to_numpy(), g[m].to_numpy()).mean()), 4) for m in MODELS}

out = {
    "task": "forecast log mean daily variance over next %d sessions" % H,
    "proxy": "overnight gap^2 + Parkinson range variance (daily OHLC)",
    "loss": "QLIKE = proxy/h - log(proxy/h) - 1 (lower is better)",
    "dm_note": "dm_t_vs_har < 0 means HAR has the lower loss; Newey-West lag %d" % H,
    "config": {"horizon": H, "min_train": MIN_TRAIN, "refit_har": REFIT_HAR, "refit_hmm": REFIT_HMM,
               "refit_garch": REFIT_GARCH, "seed": SEED},
    "n_origins": int(len(res)),
    "oos_range": [str(res.index[0].date()), str(res.index[-1].date())],
    "data_range": [str(df.index[0].date()), str(df.index[-1].date())],
    "models": {m: {k: (None if v is None else round(v, 4)) for k, v in summary[m].items()} for m in MODELS},
    "qlike_by_year": by_year,
    "regime_p_high_share_above_0.5": round(float((res["p_high"] > 0.5).mean()), 4),
    "env": {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "arch": arch.__version__, "hmmlearn": hmmlearn.__version__},
}
(ROOT / "results").mkdir(exist_ok=True)
hist = pd.DataFrame({"realized_next5_vol_ann": np.sqrt(res["proxy"] * 252.0)})
for m in MODELS:
    hist[m + "_vol_ann"] = np.sqrt(res[m] * 252.0)
hist["p_high"] = res["p_high"]
hist.round(5).to_csv(ROOT / "results" / "forecast_history.csv", index_label="date")
(ROOT / "results" / "forecast_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("oos_range", "n_origins", "models", "qlike_by_year")}, indent=2))
