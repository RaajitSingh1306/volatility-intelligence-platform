"""Tests for causal regimes and forecasting. Synthetic data is used for tests only, never for results."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forecast import daily_variance, qlike, walk_forward  # noqa: E402
from regimes_causal import filter_probs, fit_hmm  # noqa: E402


def synthetic_ohlc(n=900, seed=1):
    rng = np.random.default_rng(seed)
    sig = np.empty(n)
    sig[0] = 0.01
    for t in range(1, n):
        sig[t] = np.sqrt(2e-6 + 0.08 * (sig[t - 1] * rng.standard_normal()) ** 2 + 0.9 * sig[t - 1] ** 2)
    close = [100.0]
    rows = []
    for t in range(n):
        gap = sig[t] * 0.5 * rng.standard_normal()
        o = close[-1] * np.exp(gap)
        steps = np.cumsum(sig[t] * rng.standard_normal(20) / np.sqrt(20))
        path = o * np.exp(np.concatenate([[0.0], steps]))
        rows.append((o, path.max(), path.min(), path[-1]))
        close.append(path[-1])
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)


def test_daily_variance_positive():
    assert (daily_variance(synthetic_ohlc()) > 0).all()


def test_qlike_zero_at_truth_and_positive_elsewhere():
    a = np.array([1.0, 2.0, 3.0])
    assert np.allclose(qlike(a, a), 0.0)
    assert (qlike(a, a * 1.5) > 0).all() and (qlike(a, a * 0.5) > 0).all()


def test_filter_is_causal():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-1, 0.3, 200), rng.normal(1, 0.5, 100), rng.normal(-1, 0.3, 200)])
    p = fit_hmm(x[:300])
    full = filter_probs(p, x)
    part = filter_probs(p, x[:250])
    assert np.allclose(full[:250], part)


def test_hmm_states_ordered_by_mean():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-1, 0.3, 300), rng.normal(1, 0.5, 150)])
    p = fit_hmm(x)
    assert p["mu"][0] < p["mu"][1]


def test_walk_forward_has_no_lookahead():
    """Forecasts for early origins must not change when later data is removed or altered."""
    df = synthetic_ohlc(n=760)
    full, _ = walk_forward(df, min_train=400)
    for n_cut in (560, 640):
        part, _ = walk_forward(df.iloc[:n_cut], min_train=400)
        common = part.index.intersection(full.index)
        assert len(common) > 100
        for m in ["rw", "ewma", "har", "har_regime", "garch"]:
            assert np.allclose(part.loc[common, m], full.loc[common, m], rtol=1e-6), (n_cut, m)
    altered = df.copy()
    altered.iloc[650:, :] = altered.iloc[650:, :] * 1.3
    alt, _ = walk_forward(altered, min_train=400)
    common2 = alt.index.intersection(full.index)
    early = common2[common2 < df.index[640 - 5]]
    for m in ["har", "har_regime", "garch"]:
        assert np.allclose(alt.loc[early, m], full.loc[early, m], rtol=1e-6), m
