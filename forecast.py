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
    gap = np.log(df["Open"] / df["Close"].shift(1)) ** 2
    rng = np.log(df["High"] / df["Low"]) ** 2 / (4 * np.log(2))
    v = (gap + rng).iloc[1:]
    if not (v > 0).all():
        raise ValueError("non-positive variance proxy")
    return v


def build_frame(df):
    v = daily_variance(df)
    r = np.log(df["Close"]).diff().loc[v.index]
    f = pd.DataFrame({"v": v, "r": r})
    f["x_d"] = np.log(f["v"])
    f["x_w"] = np.log(f["v"].rolling(5).mean())
    f["x_m"] = np.log(f["v"].rolling(22).mean())
    f["y"] = np.log(f["v"].rolling(H).mean().shift(-H))   # log mean var over t+1..t+H
    f["y_level"] = f["v"].rolling(H).mean().shift(-H)
    return f


def _ols(X, y):
    Xc = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(Xc, y, rcond=None)[0]
    resid = y - Xc @ beta
    return beta, float(resid.var(ddof=Xc.shape[1]))


def _predict(beta, s2, X):
    Xc = np.column_stack([np.ones(len(X)), X])
    return np.exp(Xc @ beta + 0.5 * s2)       # lognormal mean correction


def qlike(proxy, h):
    ratio = proxy / h
    return ratio - np.log(ratio) - 1.0


def walk_forward(df, seed=0, min_train=MIN_TRAIN):
    f = build_frame(df)
    feat = f.dropna(subset=["x_m"]).index[0]
    f = f.loc[feat:].copy()
    n = len(f)
    X = f[["x_d", "x_w", "x_m"]].to_numpy()
    y = f["y"].to_numpy()
    yl = f["y_level"].to_numpy()
    r = f["r"].to_numpy() * 100.0
    origins = np.arange(min_train, n - H)        # forecast made at close of day t
    out = {k: np.full(n, np.nan) for k in ["rw", "ewma", "har", "har_regime", "garch", "p_high"]}

    # EWMA of the variance proxy (lambda 0.94), uses data up to t
    out["ewma"] = f["v"].ewm(alpha=0.06, adjust=False).mean().to_numpy()
    out["rw"] = f["v"].rolling(5).mean().to_numpy()

    # causal regime probability, refit on past window only
    obs = f["x_w"].to_numpy()
    p_high_all = np.full(n, np.nan)
    p_oos = np.full(n, np.nan)
    hmm_params = {}
    for start in range(min_train, n - H, REFIT_HMM):
        stop = min(start + REFIT_HMM, n - H)
        valid = np.where(~np.isnan(obs[:start + 1]))[0]
        params = fit_hmm(obs[valid], seed=seed)
        hmm_params[start] = params
        probs = filter_probs(params, obs[valid[0]:stop])   # filter from first valid obs, causal
        p_high_all[valid[0]:stop] = probs[:, 1]
        # rows before `start` are re-filtered with the newest params; they are only used for
        # in-sample regressors of the fit at this block, never as OOS forecasts
        p_for_fit = p_high_all.copy()
        p_oos[start:stop] = p_for_fit[start:stop]
        # Refit HAR OLS every REFIT_HAR (21) sessions inside this 126-session HMM block
        Xr = np.column_stack([X, p_for_fit])
        for har_start in range(start, stop, REFIT_HAR):
            har_stop = min(har_start + REFIT_HAR, stop)
            tr = np.arange(0, har_start - H + 1)       # targets fully realised by origin `har_start`
            tr0 = tr[~np.isnan(y[tr]) & ~np.isnan(X[tr]).any(axis=1)]
            b0, s0 = _ols(X[tr0], y[tr0])
            tr1 = tr[~np.isnan(y[tr]) & ~np.isnan(Xr[tr]).any(axis=1)]
            b1, s1 = _ols(Xr[tr1], y[tr1])
            out["har"][har_start:har_stop] = _predict(b0, s0, X[har_start:har_stop])
            out["har_regime"][har_start:har_stop] = _predict(b1, s1, Xr[har_start:har_stop])
    out["p_high"] = p_oos

    # GARCH(1,1)-t, refit expanding every REFIT_GARCH origins, filter updated daily with fixed params
    for start in range(min_train, n - H, REFIT_GARCH):
        stop = min(start + REFIT_GARCH, n - H)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(r[:start + 1], mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False)
            res = am.fit(disp="off", show_warning=False)
            full = arch_model(r[:stop], mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False)
            fx = full.fix(res.params)
            fc = fx.forecast(horizon=H, start=start, reindex=False, method="analytic")
        v = fc.variance.to_numpy()                       # rows = origins start..stop-1
        out["garch"][start:stop] = v.mean(axis=1) / 1e4  # pct^2 -> decimal^2

    idx = origins
    res = pd.DataFrame({k: out[k][idx] for k in ["rw", "ewma", "har", "har_regime", "garch"]}, index=f.index[idx])
    res["proxy"] = yl[idx]
    res["p_high"] = p_oos[idx]
    return res.dropna(), f


def dm_test(l1, l2, lag=H):
    """Diebold-Mariano on loss differential d = l1 - l2 with Newey-West variance. Negative t: model 1 better."""
    d = np.asarray(l1) - np.asarray(l2)
    n = len(d)
    dm = d.mean()
    dc = d - dm
    gam = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lag)]
    var = gam[0] + 2 * sum((1 - k / lag) * gam[k] for k in range(1, lag))
    return float(dm / np.sqrt(var / n))


def summarize(res):
    rows = {}
    for m in ["rw", "ewma", "garch", "har", "har_regime"]:
        q = qlike(res["proxy"].to_numpy(), res[m].to_numpy())
        rows[m] = {"qlike": float(q.mean()),
                   "rmse_log": float(np.sqrt(np.mean((np.log(res[m]) - np.log(res["proxy"])) ** 2))),
                   "dm_t_vs_har": None if m == "har" else dm_test(qlike(res["proxy"], res["har"]), q)}
    return rows


def latest_forecast(df, seed=0):
    """Forecast of mean daily variance for the H sessions after the last row, fitted on all data to date."""
    f = build_frame(df).dropna(subset=["x_m"])
    X = f[["x_d", "x_w", "x_m"]].to_numpy()
    y = f["y"].to_numpy()
    tr = np.where(~np.isnan(y))[0]                    # last H rows have no realised target yet
    beta, s2 = _ols(X[tr], y[tr])
    har = float(_predict(beta, s2, X[-1:])[0])

    obs = f["x_w"].to_numpy()
    params = fit_hmm(obs, seed=seed)
    p_high = float(filter_probs(params, obs)[-1, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = arch_model(f["r"].to_numpy() * 100.0, mean="Constant", vol="GARCH", p=1, q=1,
                         dist="t", rescale=False).fit(disp="off", show_warning=False)
        garch = float(fit.forecast(horizon=H, reindex=False).variance.to_numpy()[-1].mean() / 1e4)

    ann = lambda h: float(np.sqrt(h * 252.0))
    v = f["v"]
    return {
        "as_of": str(f.index[-1].date()),
        "horizon_sessions": H,
        "har_vol_ann": ann(har),
        "garch_vol_ann": ann(garch),
        "realized_5d_vol_ann": ann(float(v.iloc[-5:].mean())),
        "realized_22d_vol_ann": ann(float(v.iloc[-22:].mean())),
        "p_high_regime": p_high,
        "regime": "high-vol" if p_high >= 0.5 else "low-vol",
        "regime_state_median_vol_ann": [ann(float(np.exp(m))) for m in params["mu"]],
        "regime_stay_prob": [float(params["A"][0, 0]), float(params["A"][1, 1])],
        "n_train_rows": int(len(tr)),
    }
