# Volatility Intelligence Platform — Nifty 50

**Status:** Working   ·   **Demo:** [Dashboard](https://volatility-intelligence-platform.vercel.app) · [API docs](https://volatility-intelligence-platform.onrender.com/docs)   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/volatility-intelligence-platform)

Walk-forward test of whether a causal 2-state volatility-regime model improves 5-day-ahead Nifty 50 variance forecasts, and whether volatility targeting improves a long-only index position. **Headline finding:** **HAR + causal regime prob.** achieves the lowest average QLIKE (**0.2771** vs **0.2777** for plain HAR-RV; difference not significant, DM `t = 0.45`). HAR-RV's advantage over the 5-day random walk (`0.3362`) is **borderline** and depends on the Newey-West lag (`t = -2.00` at lag 5, `-1.66` at lag 10, `-1.48` at lag 20). Volatility targeting cuts max drawdown in 13/13 variants without raising Sharpe above buy-and-hold (`0.365`). _(Live values auto-refreshed by GitHub Actions inside [Results](#results) below.)_

## Problem

Portfolio managers and risk analysts running long-only Indian equity exposure (`^NSEI`) must decide how much risk to carry over the coming week and whether regime signals justify cutting equity weight to cash. This project supports **5-day-ahead volatility forecasting and drawdown control** using strictly causal, refit-on-past-only estimators.

## Dataset

- **Source:** Yahoo Finance daily OHLC for `^NSEI` (Nifty 50), stored in `data/nifty_ohlcv.csv` (refreshed weekdays at 11:30 UTC via `.github/workflows/refresh.yml`).
- **Size & time range:** 3,179 daily bars from `2014-01-03` to `2026-12-11` (see `results/run_manifest.json` for latest SHA-256 and dates).
- **Target:** Log mean daily variance over the next 5 trading sessions (overnight gap² + Parkinson range variance).
- **License:** Yahoo Finance public market data terms (research use; not audited exchange tick data).

## Data transformations

- **Validation** (`data_checks.py`): drops impossible OHLC bars and duplicate dates; raises on fewer than 1,500 rows or any daily move > 25%.
- **Variance proxy** (`forecast.py`): overnight gap squared plus Parkinson range variance (the overnight gap contributes ~39% of Nifty variance, so range-only estimators understate it).
- **Split:** Expanding-window walk-forward with minimum 750 training rows (2,402 out-of-sample forecasts, `2017-03-08` to `2026-12-04`). HAR refits every 21 sessions, GARCH every 63, HMM every 126.
- **Leakage checks:** `tests/test_forecast.py` truncates/alters future data and asserts earlier forecasts are bit-identical. HMM uses **filtered** forward-recursion probabilities only (no Viterbi smoothing).

## Data limitations

- **Single index & sample size:** One equity index over ~9 years of out-of-sample forecasts with few independent volatility spikes.
- **Daily OHLC proxy:** No intraday tick realized variance; Yahoo Finance index data is unaudited and excludes dividends.
- **Assumed cash rate:** Flat 6.5% annual cash return rather than historical Indian T-bill yields.

## Approach

- **Baselines:** 5-day mean (random walk), EWMA (`λ = 0.94`), and GARCH(1,1)-t.
- **Final models:** HAR-RV (log-OLS with lognormal correction) and HAR + causal 2-state Gaussian HMM regime probability (`regimes_causal.py`).
- **Why chosen:** HAR-RV is parsimonious, fast to refit on expanding windows, and has lower QLIKE than the random walk (borderline DM `t = -2.00 / -1.66 / -1.48` at lags `5 / 10 / 20`), while explicitly testing whether causal regime filtering adds incremental signal.

## System design and implementation

```mermaid
flowchart LR
    A[Yahoo Finance ^NSEI] --> B[Validate & Proxy<br/>data.py / data_checks.py]
    B --> C[Causal HMM & Forecasters<br/>regimes_causal.py / forecast.py]
    C --> D[Vol-Targeting Backtest<br/>overlay.py]
    D --> E[Committed JSON/CSV<br/>results/]
    E --> F[Read-only FastAPI<br/>app/main.py]
    F --> G[Next.js 14 Dashboard<br/>frontend/]
```

| Layer | Stack |
| --- | --- |
| Modeling & Backtest | Python, pandas, numpy, scipy, arch (GARCH), hmmlearn |
| Serving & UI | FastAPI (read-only over `results/`), Next.js 14, Docker |
| Automation & Tests | GitHub Actions (`refresh.yml`, `ci.yml`), pytest (25 tests) |

## Repository layout

```text
volatility-intelligence-platform/
├── data.py, data_checks.py       # Download & validate ^NSEI OHLC
├── regimes_causal.py             # Causal 2-state Gaussian HMM (filtered probs)
├── forecast.py                   # Gap²+Parkinson proxy, 5 forecasters, QLIKE, DM test
├── overlay.py                    # Vol-targeting backtest & block-bootstrap CIs
├── scripts/                      # refresh.py, run_forecast_eval.py, run_overlay_backtest.py, render_readme.py
├── results/                      # Auto-refreshed JSON/CSV outputs & run_manifest.json
├── app/main.py                   # Read-only FastAPI (/health, /forecast/latest, /evaluation, /backtest, /history, /manifest)
├── frontend/                     # Next.js 14 dashboard
├── research/                     # 01_arima_null_result.ipynb (ADF, ARIMA, ARCH-LM)
└── tests/                        # 25 unit & no-lookahead tests
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Offline check & tests (matches CI)
pytest -q
python scripts/refresh.py --offline
python scripts/render_readme.py --check

# 3. Full refresh (downloads ^NSEI from Yahoo Finance)
python scripts/refresh.py && python scripts/render_readme.py

# 4. Run API & dashboard locally (two terminals; or `docker compose up`)
uvicorn app.main:app --port 8000
cp frontend/.env.local.example frontend/.env.local && npm --prefix frontend install && npm --prefix frontend run dev
```

**Expected output:** `render_readme.py --check` prints `PASS: README.md matches results/*.json.` and `pytest -q` passes 25 tests.

## Results and findings

<!-- RESULTS:START -->
## Results

_Generated by `scripts/render_readme.py` from `results/*.json`. Do not edit by hand. Reproduce: `python scripts/refresh.py` then `python scripts/render_readme.py`._

### Forecast accuracy

Task: forecast log mean daily variance over next 5 sessions. Walk-forward, refit on past data only, 2409 forecasts, 2017-03-08 to 2026-12-15. Loss: QLIKE (lower is better). DM t < 0 means HAR has the lower loss; |t| > 1.96 is significant at 5% (checked at Newey-West lags 5, 10, and 20).

| Model | QLIKE | RMSE (log var) | DM t vs HAR (lag 5 / 10 / 20) | Significant at 5% |
|---|---|---|---|---|
| Last 5-day mean (random walk) | 0.3353 | 0.7219 | -1.99 / -1.65 / -1.48 | borderline |
| EWMA (lambda 0.94) | 0.3035 | 0.6948 | -1.77 / -1.49 / -1.34 | no |
| GARCH(1,1)-t | 0.2816 | 0.6862 | -0.42 / -0.36 / -0.32 | no |
| HAR-RV | 0.2771 | 0.6682 | - | - |
| HAR + causal regime prob. | 0.2765 | 0.6683 | 0.43 / 0.39 / 0.38 | no |

Lowest average QLIKE: **HAR + causal regime prob.** (0.2765 vs 0.2771 for plain HAR-RV; difference not significant).
Borderline (depends on Newey-West lag): Last 5-day mean (random walk).
The regime probability does not add a significant gain to HAR (QLIKE 0.2765 vs 0.2771).

QLIKE by calendar year (best in bold):

| Year | Last 5-day mean (random walk) | EWMA (lambda 0.94) | GARCH(1,1)-t | HAR-RV |
|---|---|---|---|---|
| 2017 | 0.2693 | **0.1583** | 0.2077 | 0.1984 |
| 2018 | 0.3698 | 0.3409 | 0.2962 | **0.2644** |
| 2019 | 0.2832 | 0.2320 | 0.2110 | **0.1987** |
| 2020 | **0.4890** | 0.6477 | 0.5858 | 0.7121 |
| 2021 | 0.2156 | 0.1526 | 0.1448 | **0.1350** |
| 2022 | 0.2119 | 0.1707 | **0.1448** | 0.1516 |
| 2023 | 0.2492 | **0.1331** | 0.1585 | 0.1619 |
| 2024 | 0.5732 | 0.4559 | 0.4262 | **0.3873** |
| 2025 | 0.2919 | 0.2815 | 0.2877 | **0.2503** |
| 2026 | 0.3901 | 0.4379 | 0.3383 | **0.2921** |

Years won: Last 5-day mean (random walk) 1, EWMA (lambda 0.94) 2, GARCH(1,1)-t 1, HAR-RV 6.

### Volatility-targeting overlay

Weight at each close = min(1, target vol / forecast vol), earned next day, rest in cash at a constant 6.5% (assumption). Cost 0.2% per unit of turnover. Nifty 50 price returns, no dividends. 2017-03-08 to 2026-12-15, 2409 days. Sharpe difference CI: circular block, block=20, reps=2000.

| Strategy | Sharpe | Ann. return | Ann. vol | Max drawdown | Avg weight | Turnover / yr | Sharpe diff vs B&H (95% CI) |
|---|---|---|---|---|---|---|---|
| Buy and hold | 0.357 | 11.4% | 16.2% | -38.4% | 1.00 | 0 | - |
| har_target_10 | -0.011 | 5.9% | 9.8% | -20.7% | 0.75 | 11.8 | [-0.60, -0.16] |
| har_target_12 | 0.090 | 7.0% | 11.4% | -23.0% | 0.86 | 9.4 | [-0.48, -0.06] |
| har_target_15 | 0.225 | 8.8% | 13.0% | -25.9% | 0.94 | 5.1 | [-0.30, 0.03] |
| har_target_18 | 0.300 | 10.0% | 14.0% | -28.5% | 0.98 | 2.6 | [-0.18, 0.06] |
| garch_target_10 | 0.162 | 7.8% | 9.7% | -17.1% | 0.74 | 5.2 | [-0.43, 0.02] |
| garch_target_12 | 0.198 | 8.3% | 11.4% | -20.3% | 0.86 | 4.5 | [-0.39, 0.04] |
| garch_target_15 | 0.273 | 9.5% | 13.0% | -23.6% | 0.94 | 2.4 | [-0.27, 0.09] |
| garch_target_18 | 0.316 | 10.2% | 13.8% | -26.1% | 0.97 | 1.2 | [-0.19, 0.10] |
| rw_target_10 | 0.009 | 6.1% | 10.1% | -23.0% | 0.80 | 10.5 | [-0.66, -0.03] |
| rw_target_12 | 0.135 | 7.5% | 11.2% | -23.3% | 0.87 | 7.7 | [-0.51, 0.07] |
| rw_target_15 | 0.257 | 9.2% | 12.3% | -21.7% | 0.93 | 4.7 | [-0.34, 0.16] |
| rw_target_18 | 0.321 | 10.2% | 13.1% | -20.6% | 0.96 | 3.1 | [-0.25, 0.20] |
| regime_filter_p_high_0.5 | -0.422 | 2.1% | 9.1% | -29.3% | 0.64 | 11.9 | [-1.40, -0.16] |

Max drawdown smaller than buy-and-hold in 13 of 13 variants. Sharpe above buy-and-hold in 0 of 13. Sharpe difference significantly positive in 0, significantly negative in 4.

### Latest forecast (snapshot of the last run)

As of the close on **2026-12-22**, for the next 5 sessions:

- HAR-RV volatility forecast: 13.8% annualised
- GARCH(1,1)-t volatility forecast: 12.5% annualised
- Realised (range-based) volatility, last 5 / 22 sessions: 10.8% / 13.9%
- Regime: **low-vol** (P(high-vol state) = 0.006). The two HMM states have median volatility 10.1% (low) and 19.1% (high); the states are fitted, not fixed volatility bands.

Run: 2026-12-22T18:05:33Z UTC, data 2014-01-03 to 2026-12-22 (3186 rows), commit 43993faa, Linux-7.0.0-1020-azure-x86_64-with-glibc2.39, Python 3.12.10.

### Claim table

| Claim | Evidence file | Caveat |
|---|---|---|
| Expanding walk-forward evaluation (2409 origins, HAR refit 21d, GARCH 63d, HMM 126d) achieves HAR-RV QLIKE 0.2771 | `results/forecast_eval.json`, `tests/test_forecast.py` | Daily OHLC gap^2 + Parkinson proxy (no intraday ticks) |
| Causal filtered HMM regime probability does not improve HAR (QLIKE 0.2765 vs 0.2771) | `results/forecast_eval.json` | 2-state Gaussian HMM refit every 126 sessions on past data only |
| Volatility-targeting overlay cuts max drawdown below Buy & Hold (-38.4%) across all 13 variants without raising Sharpe (0.357) | `results/overlay_backtest.json` | Nifty 50 price returns (no dividends), flat 6.5% cash rate, 20 bps turnover cost |
<!-- RESULTS:END -->

**What didn't work (including v1–v3 history):**
- **ARIMA return forecasting (`research/01_arima_null_result.ipynb`):** daily log returns show no useful linear predictability, motivating volatility modeling instead.
- **Full-sample HMM + XGBoost (v1–v3):** earlier versions used Viterbi smoothing (look-ahead) and XGBoost, whose pooled AUC ranged `0.557–0.711` across 10 seeds (`results/seed_sensitivity.json`) — below persistence (`0.9455`). Removed and replaced; predecessor repos are archived: [Volatility-Regime-Classifier](https://github.com/RaajitSingh1306/Volatility-Regime-Classifier), [volatility-classifier-simplified](https://github.com/RaajitSingh1306/volatility-classifier-simplified).
- **2020 crash:** HAR-RV performed worst among the four forecasters in 2020 (`QLIKE 0.7121`).
- **Volatility targeting for alpha:** all 13 overlay variants lowered drawdown but 0/13 beat buy-and-hold Sharpe (4/13 were significantly worse).

## Project limitations

- **Drawdown reducer, not alpha:** Overlay results do not justify volatility targeting for higher Sharpe on this sample.
- **Bootstrap assumptions:** Circular block bootstrap (`block=20`) assumes dependence decays within 20 trading days.
- **Read-only live API:** Render serves committed `results/` only; free-tier cold starts require dashboard retries.

## Possible upgrades

1. **Historical T-bill cash curve:** Replace the flat 6.5% cash assumption with actual 91-day Indian T-bill yields.
2. **Intraday realized variance:** Incorporate 5-minute Nifty 50 data (or India VIX) to reduce noise vs the daily gap² + Parkinson proxy.
3. **Multi-index generalization:** Extend walk-forward evaluation to Bank Nifty, Nifty Midcap 100, and S&P 500 to test cross-market robustness.
4. **HAR-J / leverage terms:** Add jump and asymmetric negative-return terms to test whether 2020-style spike errors shrink.
5. **Transaction-cost sensitivity:** Evaluate overlay turnover under realistic ETF/futures bid-ask spreads and slippage regimes.

## License

[MIT License](LICENSE). Research code, not investment advice.
