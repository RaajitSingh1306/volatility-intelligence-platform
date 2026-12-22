"""Volatility-targeting overlay driven by out-of-sample variance forecasts.

At the close of day t the weight in the index is w_t = clip(target_daily_vol / sqrt(h_t), 0, 1),
where h_t is the forecast mean daily variance for t+1..t+5 made with data up to t. The weight
earns the next day's return; the rest sits in cash at a constant rate. No leverage.
Returns are Nifty 50 price returns (no dividends).
"""
import numpy as np

COST = 0.002          # 0.1% fee + 0.1% slippage per unit of turnover
RF_ANNUAL = 0.065     # constant assumption, not a data series
TARGETS = (0.10, 0.12, 0.15, 0.18)


def vol_target_weights(forecast_var, target_ann):
    """Compute unlevered daily index weights clipped to [0, 1] for a target annualized vol."""
    weights = (target_ann / np.sqrt(252.0)) / np.sqrt(np.asarray(forecast_var, dtype=float))
    return np.clip(weights, 0.0, 1.0)


def apply_weights(weights, r_next, cost=COST, rf_annual=RF_ANNUAL):
    """Net daily returns. weights[t] is decided at close t and earns r_next[t] = return from t to t+1."""
    weights = np.asarray(weights, dtype=float)
    r_next = np.asarray(r_next, dtype=float)
    prev_weights = np.concatenate([[weights[0]], weights[:-1]])  # no cost to enter on the first day
    turnover = np.abs(weights - prev_weights)
    return weights * r_next + (1.0 - weights) * (rf_annual / 252.0) - cost * turnover, turnover


def max_drawdown(returns):
    """Return the minimum peak-to-trough drawdown over a simple return series."""
    equity = np.cumprod(1.0 + np.asarray(returns))
    return float((equity / np.maximum.accumulate(equity) - 1.0).min())


def stats(returns, periods_per_year, rf_annual=RF_ANNUAL):
    """Compute annualized return, volatility, Sharpe ratio, and max drawdown."""
    returns = np.asarray(returns, dtype=float)
    excess_ret = returns - rf_annual / 252.0
    ann_ret = float(np.prod(1.0 + returns) ** (periods_per_year / len(returns)) - 1.0)
    ann_vol = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = float(excess_ret.mean() / excess_ret.std(ddof=1) * np.sqrt(periods_per_year))
    return {"ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe, "max_drawdown": max_drawdown(returns)}


def sharpe_diff_ci(r_a, r_b, periods_per_year, reps=2000, block=20, seed=0, rf_annual=RF_ANNUAL):
    """Circular block bootstrap of Sharpe(a) - Sharpe(b) on paired daily returns."""
    rng = np.random.default_rng(seed)
    excess_a = np.asarray(r_a) - rf_annual / 252.0
    excess_b = np.asarray(r_b) - rf_annual / 252.0
    n_obs = len(excess_a)
    n_blocks = int(np.ceil(n_obs / block))
    diffs = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n_obs, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_obs] % n_obs
        sharpe_a = excess_a[idx].mean() / excess_a[idx].std(ddof=1)
        sharpe_b = excess_b[idx].mean() / excess_b[idx].std(ddof=1)
        diffs[i] = (sharpe_a - sharpe_b) * np.sqrt(periods_per_year)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
