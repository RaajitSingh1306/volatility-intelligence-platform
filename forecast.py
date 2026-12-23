"""Volatility forecasting: HAR-RV vs GARCH vs naive baselines, walk-forward, no look-ahead.

Target: log of the mean daily variance over the next H sessions.
Daily variance proxy: overnight gap^2 + Parkinson range variance (daily OHLC only, no intraday).
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from regimes_causal import filter_probs, fit_hmm

H = 5
MIN_TRAIN = 750
REFIT_HAR = 21
REFIT_HMM = 126
REFIT_GARCH = 63


def daily_variance(df):
    """Compute daily variance proxy as overnight gap^2 plus Parkinson range variance."""
    gap_var = np.log(df["Open"] / df["Close"].shift(1)) ** 2
    range_var = np.log(df["High"] / df["Low"]) ** 2 / (4 * np.log(2))
    daily_var = (gap_var + range_var).iloc[1:]
    if not (daily_var > 0).all():
        raise ValueError("non-positive variance proxy")
    return daily_var


def build_frame(df):
    """Build HAR-RV feature columns (daily, 5-day, 22-day log variance) and H-day target."""
    daily_var = daily_variance(df)
    log_ret = np.log(df["Close"]).diff().loc[daily_var.index]
    frame = pd.DataFrame({"v": daily_var, "r": log_ret})
    frame["x_d"] = np.log(frame["v"])
    frame["x_w"] = np.log(frame["v"].rolling(5).mean())
    frame["x_m"] = np.log(frame["v"].rolling(22).mean())
    frame["y"] = np.log(frame["v"].rolling(H).mean().shift(-H))   # log mean var over t+1..t+H
    frame["y_level"] = frame["v"].rolling(H).mean().shift(-H)
    return frame


def _ols(X, y):
    """Fit ordinary least squares with intercept and return (beta, residual variance)."""
    X_design = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X_design, y, rcond=None)[0]
    resid = y - X_design @ beta
    return beta, float(resid.var(ddof=X_design.shape[1]))


def _predict(beta, resid_var, X):
    """Predict level variance from log-OLS parameters using the lognormal mean correction."""
    X_design = np.column_stack([np.ones(len(X)), X])
    return np.exp(X_design @ beta + 0.5 * resid_var)


def qlike(proxy, forecast_var):
    """Compute QLIKE loss: proxy / forecast - log(proxy / forecast) - 1 (lower is better)."""
    ratio = proxy / forecast_var
    return ratio - np.log(ratio) - 1.0


def walk_forward(df, seed=0, min_train=MIN_TRAIN):
    """Run expanding-window walk-forward variance forecasts without look-ahead bias.

    Refits HMM every REFIT_HMM sessions, HAR OLS every REFIT_HAR sessions, and
    GARCH(1,1)-t every REFIT_GARCH sessions. Returns (results_df, feature_frame).
    """
    frame = build_frame(df)
    first_valid_idx = frame.dropna(subset=["x_m"]).index[0]
    frame = frame.loc[first_valid_idx:].copy()
    n_rows = len(frame)
    X = frame[["x_d", "x_w", "x_m"]].to_numpy()
    y = frame["y"].to_numpy()
    y_level = frame["y_level"].to_numpy()
    returns_pct = frame["r"].to_numpy() * 100.0
    origins = np.arange(min_train, n_rows - H)        # forecast made at close of day t
    forecasts = {
        key: np.full(n_rows, np.nan)
        for key in ["rw", "ewma", "har", "har_regime", "garch", "p_high"]
    }

    # EWMA of the variance proxy (lambda 0.94), uses data up to t
    forecasts["ewma"] = frame["v"].ewm(alpha=0.06, adjust=False).mean().to_numpy()
    forecasts["rw"] = frame["v"].rolling(5).mean().to_numpy()

    # causal regime probability, refit on past window only
    regime_obs = frame["x_w"].to_numpy()
    p_high_filtered = np.full(n_rows, np.nan)
    p_high_oos = np.full(n_rows, np.nan)
    hmm_params = {}
    for start in range(min_train, n_rows - H, REFIT_HMM):
        stop = min(start + REFIT_HMM, n_rows - H)
        valid = np.where(~np.isnan(regime_obs[:start + 1]))[0]
        params = fit_hmm(regime_obs[valid], seed=seed)
        hmm_params[start] = params
        probs = filter_probs(params, regime_obs[valid[0]:stop])   # filter from first valid obs, causal
        p_high_filtered[valid[0]:stop] = probs[:, 1]
        # rows before `start` are re-filtered with the newest params; they are only used for
        # in-sample regressors of the fit at this block, never as OOS forecasts
        p_for_fit = p_high_filtered.copy()
        p_high_oos[start:stop] = p_for_fit[start:stop]
        # Refit HAR OLS every REFIT_HAR (21) sessions inside this 126-session HMM block
        X_regime = np.column_stack([X, p_for_fit])
        for har_start in range(start, stop, REFIT_HAR):
            har_stop = min(har_start + REFIT_HAR, stop)
            train_idx = np.arange(0, har_start - H + 1)  # targets fully realised by origin `har_start`
            valid_base_idx = train_idx[~np.isnan(y[train_idx]) & ~np.isnan(X[train_idx]).any(axis=1)]
            beta_base, var_base = _ols(X[valid_base_idx], y[valid_base_idx])
            valid_regime_idx = train_idx[~np.isnan(y[train_idx]) & ~np.isnan(X_regime[train_idx]).any(axis=1)]
            beta_regime, var_regime = _ols(X_regime[valid_regime_idx], y[valid_regime_idx])
            forecasts["har"][har_start:har_stop] = _predict(beta_base, var_base, X[har_start:har_stop])
            forecasts["har_regime"][har_start:har_stop] = _predict(
                beta_regime, var_regime, X_regime[har_start:har_stop]
            )
    forecasts["p_high"] = p_high_oos

    # GARCH(1,1)-t, refit expanding every REFIT_GARCH origins, filter updated daily with fixed params
    for start in range(min_train, n_rows - H, REFIT_GARCH):
        stop = min(start + REFIT_GARCH, n_rows - H)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            garch_model = arch_model(
                returns_pct[:start + 1], mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
            )
            garch_fit = garch_model.fit(disp="off", show_warning=False)
            garch_full = arch_model(
                returns_pct[:stop], mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
            )
            garch_fixed = garch_full.fix(garch_fit.params)
            garch_forecast = garch_fixed.forecast(horizon=H, start=start, reindex=False, method="analytic")
        forecast_vars = garch_forecast.variance.to_numpy()       # rows = origins start..stop-1
        forecasts["garch"][start:stop] = forecast_vars.mean(axis=1) / 1e4  # pct^2 -> decimal^2

    origin_idx = origins
    results = pd.DataFrame(
        {key: forecasts[key][origin_idx] for key in ["rw", "ewma", "har", "har_regime", "garch"]},
        index=frame.index[origin_idx],
    )
    results["proxy"] = y_level[origin_idx]
    results["p_high"] = p_high_oos[origin_idx]
    return results.dropna(), frame


def dm_test(loss_1, loss_2, lag=H):
    """Diebold-Mariano on loss differential d = loss_1 - loss_2 with Newey-West variance. Negative t: model 1 better."""
    loss_diff = np.asarray(loss_1) - np.asarray(loss_2)
    n_obs = len(loss_diff)
    mean_diff = loss_diff.mean()
    centered = loss_diff - mean_diff
    autocov = [np.sum(centered[k:] * centered[:n_obs - k]) / n_obs for k in range(lag)]
    nw_var = autocov[0] + 2 * sum((1 - k / lag) * autocov[k] for k in range(1, lag))
    return float(mean_diff / np.sqrt(nw_var / n_obs))


def summarize(results):
    """Summarize mean QLIKE, log-variance RMSE, and DM t-stat vs HAR (lags 5, 10, 20) for each model."""
    rows = {}
    har_qlike = qlike(results["proxy"].to_numpy(), results["har"].to_numpy())
    for model_name in ["rw", "ewma", "garch", "har", "har_regime"]:
        model_qlike = qlike(results["proxy"].to_numpy(), results[model_name].to_numpy())
        rows[model_name] = {
            "qlike": float(model_qlike.mean()),
            "rmse_log": float(np.sqrt(np.mean((np.log(results[model_name]) - np.log(results["proxy"])) ** 2))),
            "dm_t_vs_har": None if model_name == "har" else dm_test(har_qlike, model_qlike, lag=H),
            "dm_t_vs_har_by_lag": None if model_name == "har" else {
                str(lag): float(dm_test(har_qlike, model_qlike, lag=lag)) for lag in (5, 10, 20)
            },
        }
    return rows


def latest_forecast(df, seed=0):
    """Forecast of mean daily variance for the H sessions after the last row, fitted on all data to date."""
    frame = build_frame(df).dropna(subset=["x_m"])
    X = frame[["x_d", "x_w", "x_m"]].to_numpy()
    y = frame["y"].to_numpy()
    train_idx = np.where(~np.isnan(y))[0]             # last H rows have no realised target yet
    beta, resid_var = _ols(X[train_idx], y[train_idx])
    har_var = float(_predict(beta, resid_var, X[-1:])[0])

    regime_obs = frame["x_w"].to_numpy()
    params = fit_hmm(regime_obs, seed=seed)
    p_high = float(filter_probs(params, regime_obs)[-1, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        garch_fit = arch_model(
            frame["r"].to_numpy() * 100.0, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
        ).fit(disp="off", show_warning=False)
        garch_var = float(garch_fit.forecast(horizon=H, reindex=False).variance.to_numpy()[-1].mean() / 1e4)

    def to_ann_vol(daily_var_val):
        return float(np.sqrt(daily_var_val * 252.0))

    daily_var = frame["v"]
    return {
        "as_of": str(frame.index[-1].date()),
        "horizon_sessions": H,
        "har_vol_ann": to_ann_vol(har_var),
        "garch_vol_ann": to_ann_vol(garch_var),
        "realized_5d_vol_ann": to_ann_vol(float(daily_var.iloc[-5:].mean())),
        "realized_22d_vol_ann": to_ann_vol(float(daily_var.iloc[-22:].mean())),
        "p_high_regime": p_high,
        "regime": "high-vol" if p_high >= 0.5 else "low-vol",
        "regime_state_median_vol_ann": [to_ann_vol(float(np.exp(mean_log_var))) for mean_log_var in params["mu"]],
        "regime_stay_prob": [float(params["A"][0, 0]), float(params["A"][1, 1])],
        "n_train_rows": int(len(train_idx)),
    }
