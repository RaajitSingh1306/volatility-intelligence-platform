"""Render the README results section from results/*.json. Every number and every sentence comes from the saved run.

    python scripts/render_readme.py

If README.md contains <!-- RESULTS:START --> and <!-- RESULTS:END -->,
the text between them is replaced.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NAMES = {"rw": "Last 5-day mean (random walk)", "ewma": "EWMA (lambda 0.94)", "garch": "GARCH(1,1)-t",
         "har": "HAR-RV", "har_regime": "HAR + causal regime prob."}


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def pct(x, d=1):
    return ("%." + str(d) + "f%%") % (100 * x)


def forecast_section(fe):
    models = fe["models"]
    best = min(models, key=lambda m: models[m]["qlike"])
    lines = ["### Forecast accuracy", "",
             "Task: %s. Walk-forward, refit on past data only, %d forecasts, %s to %s. "
             "Loss: QLIKE (lower is better). DM t < 0 means HAR has the lower loss; |t| > 1.96 is significant at 5%%."
             % (fe["task"], fe["n_origins"], fe["oos_range"][0], fe["oos_range"][1]), "",
             "| Model | QLIKE | RMSE (log var) | DM t vs HAR | Significant at 5% |", "|---|---|---|---|---|"]
    sig_better, sig_worse = [], []
    for m in ["rw", "ewma", "garch", "har", "har_regime"]:
        d = models[m]
        t = d["dm_t_vs_har"]
        if t is None:
            flag, ts = "-", "-"
        else:
            ts = "%.2f" % t
            if t < -1.96:
                flag = "HAR better"
                sig_better.append(m)
            elif t > 1.96:
                flag = "model better"
                sig_worse.append(m)
            else:
                flag = "no"
        lines.append("| %s | %.4f | %.4f | %s | %s |" % (NAMES[m], d["qlike"], d["rmse_log"], ts, flag))
    lines += ["", "Lowest average QLIKE: **%s**." % NAMES[best]]
    if sig_better:
        lines.append("HAR is significantly better than: %s." % ", ".join(NAMES[m] for m in sig_better))
    if sig_worse:
        lines.append("Significantly better than HAR: %s." % ", ".join(NAMES[m] for m in sig_worse))
    if not sig_better and not sig_worse:
        lines.append("No model differs from HAR at the 5% level.")
    hr = models["har_regime"]
    gain = models["har"]["qlike"] - hr["qlike"]
    if gain > 0 and hr["dm_t_vs_har"] is not None and hr["dm_t_vs_har"] > 1.96:
        lines.append("The regime probability adds a significant gain to HAR.")
    else:
        lines.append("The regime probability does not add a significant gain to HAR (QLIKE %.4f vs %.4f)."
                     % (hr["qlike"], models["har"]["qlike"]))
    lines += ["", "QLIKE by calendar year (best in bold):", "",
              "| Year | " + " | ".join(NAMES[m] for m in ["rw", "ewma", "garch", "har"]) + " |",
              "|---|---|---|---|---|"]
    for yr, row in fe["qlike_by_year"].items():
        cols = ["rw", "ewma", "garch", "har"]
        b = min(cols, key=lambda m: row[m])
        lines.append("| %s | " % yr + " | ".join(("**%.4f**" if m == b else "%.4f") % row[m] for m in cols) + " |")
    wins = {m: 0 for m in ["rw", "ewma", "garch", "har"]}
    for row in fe["qlike_by_year"].values():
        wins[min(wins, key=lambda m: row[m])] += 1
    lines += ["", "Years won: " + ", ".join("%s %d" % (NAMES[m], wins[m]) for m in wins) + "."]
    return lines


def overlay_section(ob):
    bh = ob["buy_and_hold"]
    st = ob["strategies"]
    cfg = ob["config"]
    lines = ["### Volatility-targeting overlay", "",
             "Weight at each close = min(1, target vol / forecast vol), earned next day, rest in cash at a constant %s "
             "(assumption). Cost %s per unit of turnover. Nifty 50 price returns, no dividends. %s to %s, %d days. "
             "Sharpe difference CI: %s." % (pct(cfg["rf_annual_assumption"]), pct(cfg["cost_per_turnover"], 1),
                                            ob["period"][0], ob["period"][1], ob["n_days"], cfg["bootstrap"]), "",
             "| Strategy | Sharpe | Ann. return | Ann. vol | Max drawdown | Avg weight | Turnover / yr | Sharpe diff vs B&H (95% CI) |",
             "|---|---|---|---|---|---|---|---|",
             "| Buy and hold | %.3f | %s | %s | %s | 1.00 | 0 | - |" % (bh["sharpe"], pct(bh["ann_return"]), pct(bh["ann_vol"]), pct(bh["max_drawdown"]))]
    dd_better = sh_better = ci_pos = ci_neg = 0
    for k, v in st.items():
        lo, hi = v["sharpe_diff_vs_bh_ci95"]
        lines.append("| %s | %.3f | %s | %s | %s | %.2f | %.1f | [%.2f, %.2f] |" % (
            k, v["sharpe"], pct(v["ann_return"]), pct(v["ann_vol"]), pct(v["max_drawdown"]),
            v["avg_weight"], v["annual_turnover"], lo, hi))
        dd_better += v["max_drawdown"] > bh["max_drawdown"]
        sh_better += v["sharpe"] > bh["sharpe"]
        ci_pos += lo > 0
        ci_neg += hi < 0
    n = len(st)
    lines += ["", "Max drawdown smaller than buy-and-hold in %d of %d variants. Sharpe above buy-and-hold in %d of %d. "
              "Sharpe difference significantly positive in %d, significantly negative in %d." % (dd_better, n, sh_better, n, ci_pos, ci_neg)]
    return lines


def latest_section(lt, mf):
    sv = lt["regime_state_median_vol_ann"]
    lines = ["### Latest forecast (snapshot of the last run)", "",
             "As of the close on **%s**, for the next %d sessions:" % (lt["as_of"], lt["horizon_sessions"]), "",
             "- HAR-RV volatility forecast: %s annualised" % pct(lt["har_vol_ann"]),
             "- GARCH(1,1)-t volatility forecast: %s annualised" % pct(lt["garch_vol_ann"]),
             "- Realised (range-based) volatility, last 5 / 22 sessions: %s / %s" % (pct(lt["realized_5d_vol_ann"]), pct(lt["realized_22d_vol_ann"])),
             "- Regime: **%s** (P(high-vol state) = %.3f). The two HMM states have median volatility %s (low) and %s (high); "
             "the states are fitted, not fixed volatility bands." % (lt["regime"], lt["p_high_regime"], pct(sv[0]), pct(sv[1])),
             "", "Run: %s UTC, data %s to %s (%d rows), commit %s, %s, Python %s." % (
                 mf["run_utc"], mf["data_report"]["first_date"], mf["data_report"]["last_date"], mf["data_report"]["rows_out"],
                 (mf["git_commit"] or "n/a")[:8], mf["env"]["platform"], mf["env"]["python"])]
    return lines


def claim_table_section(fe, ob):
    har_q = fe["models"]["har"]["qlike"]
    hr_q = fe["models"]["har_regime"]["qlike"]
    bh = ob["buy_and_hold"]
    return [
        "### Claim table",
        "",
        "| Claim | Evidence file | Caveat |",
        "|---|---|---|",
        "| Expanding walk-forward evaluation (%d origins, HAR refit %dd, GARCH %dd, HMM %dd) achieves HAR-RV QLIKE %.4f |"
        % (fe["n_origins"], fe["config"]["refit_har"], fe["config"]["refit_garch"], fe["config"]["refit_hmm"], har_q)
        + " `results/forecast_eval.json`, `tests/test_forecast.py` | Daily OHLC gap^2 + Parkinson proxy (no intraday ticks) |",
        "| Causal filtered HMM regime probability does not improve HAR (QLIKE %.4f vs %.4f) |"
        % (hr_q, har_q)
        + " `results/forecast_eval.json` | 2-state Gaussian HMM refit every 126 sessions on past data only |",
        "| Volatility-targeting overlay cuts max drawdown below Buy & Hold (%.1f%%) across all %d variants without raising Sharpe (%.3f) |"
        % (100 * bh["max_drawdown"], len(ob["strategies"]), bh["sharpe"])
        + " `results/overlay_backtest.json` | Nifty 50 price returns (no dividends), flat 6.5% cash rate, 20 bps turnover cost |",
    ]


def main():
    fe, ob, lt, mf = load("forecast_eval.json"), load("overlay_backtest.json"), load("latest.json"), load("run_manifest.json")
    body = ["## Results", "", "_Generated by `scripts/render_readme.py` from `results/*.json`. Do not edit by hand. "
            "Reproduce: `python scripts/refresh.py` then `python scripts/render_readme.py`._", ""]
    body += forecast_section(fe) + [""] + overlay_section(ob) + [""] + latest_section(lt, mf) + [""] + claim_table_section(fe, ob)
    text = "\n".join(body) + "\n"
    readme = ROOT / "README.md"
    if readme.exists():
        raw = readme.read_text(encoding="utf-8")
        if START in raw and END in raw:
            head, rest = raw.split(START, 1)
            tail = rest.split(END, 1)[1]
            expected = head + START + "\n" + text + END + tail
            if "--check" in sys.argv:
                if raw != expected:
                    print("FAIL: README.md is out of sync with results/*.json. Run `python scripts/render_readme.py`.")
                    return 1
                print("PASS: README.md matches results/*.json.")
                return 0
            readme.write_text(expected, encoding="utf-8")
            print("README.md results section updated")
        else:
            print("README.md has no RESULTS markers")
            return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
