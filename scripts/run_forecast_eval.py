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
eval_df, _ = walk_forward(df, seed=SEED)
summary = summarize(eval_df)

by_year = {}
for year, year_df in eval_df.groupby(eval_df.index.year):
    by_year[int(year)] = {
        model_name: round(float(qlike(year_df["proxy"].to_numpy(), year_df[model_name].to_numpy()).mean()), 4)
        for model_name in MODELS
    }

payload = {
    "task": "forecast log mean daily variance over next %d sessions" % H,
    "proxy": "overnight gap^2 + Parkinson range variance (daily OHLC)",
    "loss": "QLIKE = proxy/h - log(proxy/h) - 1 (lower is better)",
    "dm_note": "dm_t_vs_har < 0 means HAR has the lower loss; Newey-West lag %d (also reported at lags 5, 10, 20)" % H,
    "config": {"horizon": H, "min_train": MIN_TRAIN, "refit_har": REFIT_HAR, "refit_hmm": REFIT_HMM,
               "refit_garch": REFIT_GARCH, "seed": SEED},
    "n_origins": int(len(eval_df)),
    "oos_range": [str(eval_df.index[0].date()), str(eval_df.index[-1].date())],
    "data_range": [str(df.index[0].date()), str(df.index[-1].date())],
    "models": {
        model_name: {
            metric: (
                None if val is None else (
                    {k: round(v, 4) for k, v in val.items()} if isinstance(val, dict) else round(val, 4)
                )
            )
            for metric, val in summary[model_name].items()
        }
        for model_name in MODELS
    },
    "qlike_by_year": by_year,
    "regime_p_high_share_above_0.5": round(float((eval_df["p_high"] > 0.5).mean()), 4),
    "env": {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "arch": arch.__version__, "hmmlearn": hmmlearn.__version__},
}
(ROOT / "results").mkdir(exist_ok=True)
history_df = pd.DataFrame({"realized_next5_vol_ann": np.sqrt(eval_df["proxy"] * 252.0)})
for model_name in MODELS:
    history_df[model_name + "_vol_ann"] = np.sqrt(eval_df[model_name] * 252.0)
history_df["p_high"] = eval_df["p_high"]
history_df.round(8).to_csv(ROOT / "results" / "forecast_history.csv", index_label="date")
(ROOT / "results" / "forecast_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps({key: payload[key] for key in ("oos_range", "n_origins", "models", "qlike_by_year")}, indent=2))
