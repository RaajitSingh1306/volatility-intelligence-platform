"""Volatility-targeting overlay driven by out-of-sample variance forecasts.

At the close of day t the weight in the index is w_t = clip(target_daily_vol / sqrt(h_t), 0, 1),
where h_t is the forecast mean daily variance for t+1..t+5 made with data up to t. The weight
earns the next day's return; the rest sits in cash at a constant rate. No leverage.
Returns are Nifty 50 price returns (no dividends).
"""
import numpy as np
import pandas as pd

COST = 0.002          # 0.1% fee + 0.1% slippage per unit of turnover
RF_ANNUAL = 0.065     # constant assumption, not a data series
TARGETS = (0.10, 0.12, 0.15, 0.18)


def vol_target_weights(h, target_ann):
    w = (target_ann / np.sqrt(252.0)) / np.sqrt(np.asarray(h, dtype=float))
    return np.clip(w, 0.0, 1.0)


def apply_weights(w, r_next, cost=COST, rf_annual=RF_ANNUAL):
    """Net daily returns. w[t] is decided at close t and earns r_next[t] = return from t to t+1."""
    w = np.asarray(w, dtype=float)
    r_next = np.asarray(r_next, dtype=float)
    prev = np.concatenate([[w[0]], w[:-1]])          # no cost to enter on the first day
    turnover = np.abs(w - prev)
    return w * r_next + (1.0 - w) * (rf_annual / 252.0) - cost * turnover, turnover


def max_drawdown(r):
    eq = np.cumprod(1.0 + np.asarray(r))
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def stats(r, ppy, rf_annual=RF_ANNUAL):
    r = np.asarray(r, dtype=float)
    ex = r - rf_annual / 252.0
    ann_ret = float(np.prod(1.0 + r) ** (ppy / len(r)) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(ppy))
    sharpe = float(ex.mean() / ex.std(ddof=1) * np.sqrt(ppy))
    return {"ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe, "max_drawdown": max_drawdown(r)}


def sharpe_diff_ci(r_a, r_b, ppy, reps=2000, block=20, seed=0, rf_annual=RF_ANNUAL):
    """Circular block bootstrap of Sharpe(a) - Sharpe(b) on paired daily returns."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(r_a) - rf_annual / 252.0, np.asarray(r_b) - rf_annual / 252.0
    n = len(a)
    nb = int(np.ceil(n / block))
    diffs = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        sa = a[idx].mean() / a[idx].std(ddof=1)
        sb = b[idx].mean() / b[idx].std(ddof=1)
        diffs[i] = (sa - sb) * np.sqrt(ppy)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
