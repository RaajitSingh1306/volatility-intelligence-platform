"""Backtest the volatility-targeting overlay on walk-forward forecasts. Writes results/overlay_backtest.json.

Run from project root:  python scripts/run_overlay_backtest.py
"""
import json
import platform
import sys
from pathlib import Path

import arch
import hmmlearn
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forecast import walk_forward  # noqa: E402
from overlay import COST, RF_ANNUAL, TARGETS, apply_weights, sharpe_diff_ci, stats, vol_target_weights  # noqa: E402

SEED = 0
df = pd.read_csv(ROOT / "data" / "nifty_ohlcv.csv", index_col=0, parse_dates=True)
hist_path = ROOT / "results" / "forecast_history.csv"
if "--from-history" in sys.argv and hist_path.exists():
    history_df = pd.read_csv(hist_path, index_col="date", parse_dates=True)
    forecasts = pd.DataFrame(
        {
            "har": (history_df["har_vol_ann"] ** 2) / 252.0,
            "garch": (history_df["garch_vol_ann"] ** 2) / 252.0,
            "rw": (history_df["rw_vol_ann"] ** 2) / 252.0,
            "p_high": history_df["p_high"],
        },
        index=history_df.index,
    )
else:
    forecasts, _ = walk_forward(df, seed=SEED)

r_next = df["Close"].pct_change().shift(-1).reindex(forecasts.index)
keep = r_next.notna().to_numpy()
forecasts, r_next = forecasts[keep], r_next[keep].to_numpy()
years = (forecasts.index[-1] - forecasts.index[0]).days / 365.25
periods_per_year = len(forecasts) / years

payload = {
    "description": "Vol-targeting overlay on out-of-sample forecasts; w=clip(target/sqrt(forecast),0,1); price returns, no dividends",
    "config": {"cost_per_turnover": COST, "rf_annual_assumption": RF_ANNUAL, "targets": list(TARGETS),
               "seed": SEED, "bootstrap": "circular block, block=20, reps=2000"},
    "period": [str(forecasts.index[0].date()), str(forecasts.index[-1].date())],
    "n_days": int(len(forecasts)), "sessions_per_year": round(periods_per_year, 2),
    "buy_and_hold": stats(r_next, periods_per_year),
    "strategies": {},
    "env": {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "arch": arch.__version__,
            "hmmlearn": hmmlearn.__version__},
}
for model in ("har", "garch", "rw"):
    for target_vol in TARGETS:
        weights = vol_target_weights(forecasts[model].to_numpy(), target_vol)
        net_ret, turnover = apply_weights(weights, r_next)
        metrics = stats(net_ret, periods_per_year)
        metrics["avg_weight"] = float(weights.mean())
        metrics["annual_turnover"] = float(turnover.sum() / years)
        metrics["sharpe_diff_vs_bh_ci95"] = sharpe_diff_ci(net_ret, r_next, periods_per_year, seed=SEED)
        payload["strategies"]["%s_target_%d" % (model, round(target_vol * 100))] = {
            metric: (round(val, 4) if isinstance(val, float) else [round(x, 4) for x in val] if isinstance(val, list) else val)
            for metric, val in metrics.items()
        }

# causal regime filter for comparison: in the market when P(high-vol regime) < 0.5
weights = (forecasts["p_high"].to_numpy() < 0.5).astype(float)
net_ret, turnover = apply_weights(weights, r_next)
metrics = stats(net_ret, periods_per_year)
metrics["avg_weight"] = float(weights.mean())
metrics["annual_turnover"] = float(turnover.sum() / years)
metrics["sharpe_diff_vs_bh_ci95"] = sharpe_diff_ci(net_ret, r_next, periods_per_year, seed=SEED)
payload["strategies"]["regime_filter_p_high_0.5"] = {
    metric: (round(val, 4) if isinstance(val, float) else [round(x, 4) for x in val] if isinstance(val, list) else val)
    for metric, val in metrics.items()
}
payload["buy_and_hold"] = {metric: round(val, 4) for metric, val in payload["buy_and_hold"].items()}

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "overlay_backtest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps({key: payload[key] for key in ("period", "n_days", "buy_and_hold")}, indent=2))
for name, metrics in payload["strategies"].items():
    print("%-28s sharpe %.3f  ret %.4f  vol %.4f  mdd %.4f  avgw %.2f  turn/yr %.1f  dSharpe CI %s" % (
        name, metrics["sharpe"], metrics["ann_return"], metrics["ann_vol"], metrics["max_drawdown"],
        metrics["avg_weight"], metrics["annual_turnover"], metrics["sharpe_diff_vs_bh_ci95"]))
