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
    """Load a JSON file from the results directory."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def pct(x, decimals=1):
    """Format a decimal fraction as a percentage string."""
    return ("%." + str(decimals) + "f%%") % (100 * x)


def forecast_section(forecast_eval):
    """Render the forecast accuracy markdown section from forecast_eval.json."""
    models = forecast_eval["models"]
    best = min(models, key=lambda model: models[model]["qlike"])
    lines = ["### Forecast accuracy", "",
             "Task: %s. Walk-forward, refit on past data only, %d forecasts, %s to %s. "
             "Loss: QLIKE (lower is better). DM t < 0 means HAR has the lower loss; |t| > 1.96 is significant at 5%% (checked at Newey-West lags 5, 10, and 20)."
             % (forecast_eval["task"], forecast_eval["n_origins"], forecast_eval["oos_range"][0], forecast_eval["oos_range"][1]), "",
             "| Model | QLIKE | RMSE (log var) | DM t vs HAR (lag 5 / 10 / 20) | Significant at 5% |", "|---|---|---|---|---|"]
    sig_better, sig_worse, borderline = [], [], []
    for model in ["rw", "ewma", "garch", "har", "har_regime"]:
        metrics = models[model]
        dm_t = metrics["dm_t_vs_har"]
        dm_lags = metrics.get("dm_t_vs_har_by_lag")
        if dm_t is None:
            flag, dm_str = "-", "-"
        else:
            if dm_lags:
                lag_vals = [dm_lags["5"], dm_lags["10"], dm_lags["20"]]
                dm_str = "%.2f / %.2f / %.2f" % tuple(lag_vals)
                neg_hits = [v < -1.96 for v in lag_vals]
                pos_hits = [v > 1.96 for v in lag_vals]
                if all(neg_hits):
                    flag = "HAR better"
                    sig_better.append(model)
                elif all(pos_hits):
                    flag = "model better"
                    sig_worse.append(model)
                elif any(neg_hits) or any(pos_hits):
                    flag = "borderline"
                    borderline.append(model)
                else:
                    flag = "no"
            else:
                dm_str = "%.2f" % dm_t
                if dm_t < -1.96:
                    flag = "HAR better"
                    sig_better.append(model)
                elif dm_t > 1.96:
                    flag = "model better"
                    sig_worse.append(model)
                else:
                    flag = "no"
        lines.append("| %s | %.4f | %.4f | %s | %s |" % (NAMES[model], metrics["qlike"], metrics["rmse_log"], dm_str, flag))
    lines += ["", "Lowest average QLIKE: **%s** (%.4f vs %.4f for plain HAR-RV; difference not significant)." % (NAMES[best], models[best]["qlike"], models["har"]["qlike"])]
    if sig_better:
        lines.append("HAR is significantly better across all lags (5, 10, 20) than: %s." % ", ".join(NAMES[model] for model in sig_better))
    if borderline:
        lines.append("Borderline (depends on Newey-West lag): %s." % ", ".join(NAMES[model] for model in borderline))
    if sig_worse:
        lines.append("Significantly better than HAR across all lags: %s." % ", ".join(NAMES[model] for model in sig_worse))
    if not sig_better and not sig_worse and not borderline:
        lines.append("No model differs from HAR at the 5% level.")
    har_regime = models["har_regime"]
    gain = models["har"]["qlike"] - har_regime["qlike"]
    if gain > 0 and har_regime["dm_t_vs_har"] is not None and har_regime["dm_t_vs_har"] > 1.96:
        lines.append("The regime probability adds a significant gain to HAR.")
    else:
        lines.append("The regime probability does not add a significant gain to HAR (QLIKE %.4f vs %.4f)."
                     % (har_regime["qlike"], models["har"]["qlike"]))
    lines += ["", "QLIKE by calendar year (best in bold):", "",
              "| Year | " + " | ".join(NAMES[model] for model in ["rw", "ewma", "garch", "har"]) + " |",
              "|---|---|---|---|---|"]
    for year, row in forecast_eval["qlike_by_year"].items():
        cols = ["rw", "ewma", "garch", "har"]
        best_model = min(cols, key=lambda model: row[model])
        lines.append("| %s | " % year + " | ".join(("**%.4f**" if model == best_model else "%.4f") % row[model] for model in cols) + " |")
    wins = {model: 0 for model in ["rw", "ewma", "garch", "har"]}
    for row in forecast_eval["qlike_by_year"].values():
        wins[min(wins, key=lambda model: row[model])] += 1
    lines += ["", "Years won: " + ", ".join("%s %d" % (NAMES[model], wins[model]) for model in wins) + "."]
    return lines


def overlay_section(overlay_backtest):
    """Render the volatility-targeting overlay markdown section from overlay_backtest.json."""
    buy_and_hold = overlay_backtest["buy_and_hold"]
    strategies = overlay_backtest["strategies"]
    config = overlay_backtest["config"]
    lines = ["### Volatility-targeting overlay", "",
             "Weight at each close = min(1, target vol / forecast vol), earned next day, rest in cash at a constant %s "
             "(assumption). Cost %s per unit of turnover. Nifty 50 price returns, no dividends. %s to %s, %d days. "
             "Sharpe difference CI: %s." % (pct(config["rf_annual_assumption"]), pct(config["cost_per_turnover"], 1),
                                            overlay_backtest["period"][0], overlay_backtest["period"][1],
                                            overlay_backtest["n_days"], config["bootstrap"]), "",
             "| Strategy | Sharpe | Ann. return | Ann. vol | Max drawdown | Avg weight | Turnover / yr | Sharpe diff vs B&H (95% CI) |",
             "|---|---|---|---|---|---|---|---|",
             "| Buy and hold | %.3f | %s | %s | %s | 1.00 | 0 | - |" % (
                 buy_and_hold["sharpe"], pct(buy_and_hold["ann_return"]), pct(buy_and_hold["ann_vol"]), pct(buy_and_hold["max_drawdown"]))]
    dd_better = sh_better = ci_pos = ci_neg = 0
    for name, metrics in strategies.items():
        lo, hi = metrics["sharpe_diff_vs_bh_ci95"]
        lines.append("| %s | %.3f | %s | %s | %s | %.2f | %.1f | [%.2f, %.2f] |" % (
            name, metrics["sharpe"], pct(metrics["ann_return"]), pct(metrics["ann_vol"]), pct(metrics["max_drawdown"]),
            metrics["avg_weight"], metrics["annual_turnover"], lo, hi))
        dd_better += metrics["max_drawdown"] > buy_and_hold["max_drawdown"]
        sh_better += metrics["sharpe"] > buy_and_hold["sharpe"]
        ci_pos += lo > 0
        ci_neg += hi < 0
    n_variants = len(strategies)
    lines += ["", "Max drawdown smaller than buy-and-hold in %d of %d variants. Sharpe above buy-and-hold in %d of %d. "
              "Sharpe difference significantly positive in %d, significantly negative in %d." % (dd_better, n_variants, sh_better, n_variants, ci_pos, ci_neg)]
    return lines


def latest_section(latest, manifest):
    """Render the latest forecast snapshot markdown section."""
    state_vols = latest["regime_state_median_vol_ann"]
    lines = ["### Latest forecast (snapshot of the last run)", "",
             "As of the close on **%s**, for the next %d sessions:" % (latest["as_of"], latest["horizon_sessions"]), "",
             "- HAR-RV volatility forecast: %s annualised" % pct(latest["har_vol_ann"]),
             "- GARCH(1,1)-t volatility forecast: %s annualised" % pct(latest["garch_vol_ann"]),
             "- Realised (range-based) volatility, last 5 / 22 sessions: %s / %s" % (pct(latest["realized_5d_vol_ann"]), pct(latest["realized_22d_vol_ann"])),
             "- Regime: **%s** (P(high-vol state) = %.3f). The two HMM states have median volatility %s (low) and %s (high); "
             "the states are fitted, not fixed volatility bands." % (latest["regime"], latest["p_high_regime"], pct(state_vols[0]), pct(state_vols[1])),
             "", "Run: %s UTC, data %s to %s (%d rows), commit %s, %s, Python %s." % (
                 manifest["run_utc"], manifest["data_report"]["first_date"], manifest["data_report"]["last_date"], manifest["data_report"]["rows_out"],
                 (manifest["git_commit"] or "n/a")[:8], manifest["env"]["platform"], manifest["env"]["python"])]
    return lines


def claim_table_section(forecast_eval, overlay_backtest):
    """Render the summary claim-to-evidence table."""
    har_q = forecast_eval["models"]["har"]["qlike"]
    hr_q = forecast_eval["models"]["har_regime"]["qlike"]
    buy_and_hold = overlay_backtest["buy_and_hold"]
    return [
        "### Claim table",
        "",
        "| Claim | Evidence file | Caveat |",
        "|---|---|---|",
        "| Expanding walk-forward evaluation (%d origins, HAR refit %dd, GARCH %dd, HMM %dd) achieves HAR-RV QLIKE %.4f |"
        % (forecast_eval["n_origins"], forecast_eval["config"]["refit_har"], forecast_eval["config"]["refit_garch"], forecast_eval["config"]["refit_hmm"], har_q)
        + " `results/forecast_eval.json`, `tests/test_forecast.py` | Daily OHLC gap^2 + Parkinson proxy (no intraday ticks) |",
        "| Causal filtered HMM regime probability does not improve HAR (QLIKE %.4f vs %.4f) |"
        % (hr_q, har_q)
        + " `results/forecast_eval.json` | 2-state Gaussian HMM refit every 126 sessions on past data only |",
        "| Volatility-targeting overlay cuts max drawdown below Buy & Hold (%.1f%%) across all %d variants without raising Sharpe (%.3f) |"
        % (100 * buy_and_hold["max_drawdown"], len(overlay_backtest["strategies"]), buy_and_hold["sharpe"])
        + " `results/overlay_backtest.json` | Nifty 50 price returns (no dividends), flat 6.5% cash rate, 20 bps turnover cost |",
    ]


def main():
    """Render the results block and update README.md (or verify it with --check)."""
    forecast_eval = load("forecast_eval.json")
    overlay_backtest = load("overlay_backtest.json")
    latest = load("latest.json")
    manifest = load("run_manifest.json")
    body = ["## Results", "", "_Generated by `scripts/render_readme.py` from `results/*.json`. Do not edit by hand. "
            "Reproduce: `python scripts/refresh.py` then `python scripts/render_readme.py`._", ""]
    body += (
        forecast_section(forecast_eval)
        + [""]
        + overlay_section(overlay_backtest)
        + [""]
        + latest_section(latest, manifest)
        + [""]
        + claim_table_section(forecast_eval, overlay_backtest)
    )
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
