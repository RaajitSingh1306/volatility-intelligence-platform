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
    hist = pd.read_csv(hist_path, index_col="date", parse_dates=True)
    res = pd.DataFrame(
        {
            "har": (hist["har_vol_ann"] ** 2) / 252.0,
            "garch": (hist["garch_vol_ann"] ** 2) / 252.0,
            "rw": (hist["rw_vol_ann"] ** 2) / 252.0,
            "p_high": hist["p_high"],
        },
        index=hist.index,
    )
else:
    res, _ = walk_forward(df, seed=SEED)

r_next = df["Close"].pct_change().shift(-1).reindex(res.index)
keep = r_next.notna().to_numpy()
res, r_next = res[keep], r_next[keep].to_numpy()
years = (res.index[-1] - res.index[0]).days / 365.25
ppy = len(res) / years

out = {
    "description": "Vol-targeting overlay on out-of-sample forecasts; w=clip(target/sqrt(forecast),0,1); price returns, no dividends",
    "config": {"cost_per_turnover": COST, "rf_annual_assumption": RF_ANNUAL, "targets": list(TARGETS),
               "seed": SEED, "bootstrap": "circular block, block=20, reps=2000"},
    "period": [str(res.index[0].date()), str(res.index[-1].date())],
    "n_days": int(len(res)), "sessions_per_year": round(ppy, 2),
    "buy_and_hold": stats(r_next, ppy),
    "strategies": {},
    "env": {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "arch": arch.__version__,
            "hmmlearn": hmmlearn.__version__},
}
for model in ("har", "garch", "rw"):
    for tgt in TARGETS:
        w = vol_target_weights(res[model].to_numpy(), tgt)
        net, turn = apply_weights(w, r_next)
        s = stats(net, ppy)
        s["avg_weight"] = float(w.mean())
        s["annual_turnover"] = float(turn.sum() / years)
        s["sharpe_diff_vs_bh_ci95"] = sharpe_diff_ci(net, r_next, ppy, seed=SEED)
        out["strategies"]["%s_target_%d" % (model, round(tgt * 100))] = {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, list) else v) for k, v in s.items()}

# causal regime filter for comparison: in the market when P(high-vol regime) < 0.5
w = (res["p_high"].to_numpy() < 0.5).astype(float)
net, turn = apply_weights(w, r_next)
s = stats(net, ppy)
s["avg_weight"] = float(w.mean())
s["annual_turnover"] = float(turn.sum() / years)
s["sharpe_diff_vs_bh_ci95"] = sharpe_diff_ci(net, r_next, ppy, seed=SEED)
out["strategies"]["regime_filter_p_high_0.5"] = {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, list) else v) for k, v in s.items()}
out["buy_and_hold"] = {k: round(v, 4) for k, v in out["buy_and_hold"].items()}

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "overlay_backtest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("period", "n_days", "buy_and_hold")}, indent=2))
for k, v in out["strategies"].items():
    print("%-28s sharpe %.3f  ret %.4f  vol %.4f  mdd %.4f  avgw %.2f  turn/yr %.1f  dSharpe CI %s" % (
        k, v["sharpe"], v["ann_return"], v["ann_vol"], v["max_drawdown"], v["avg_weight"], v["annual_turnover"], v["sharpe_diff_vs_bh_ci95"]))
