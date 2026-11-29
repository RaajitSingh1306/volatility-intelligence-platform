"""Causal (filtered) volatility regimes.

A 2-state Gaussian HMM on log 5-day-mean variance. Parameters are fitted on a past window only;
the state probability at day t comes from the forward (filtering) recursion, which uses data up
to day t and nothing later. This replaces the full-sample Viterbi labels of the old pipeline.
"""
import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm


def fit_hmm(x, n_states=2, seed=0):
    """Fit on a 1-D observation array. Returns a model with states ordered by mean (0 = low)."""
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    best, best_ll = None, -np.inf
    for k in range(5):  # a few restarts: EM is local
        m = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=200,
                        tol=1e-4, random_state=seed + k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.fit(x)
                ll = m.score(x)
            except Exception:
                continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("HMM fit failed")
    order = np.argsort(best.means_.ravel())
    return {
        "pi": best.startprob_[order],
        "A": best.transmat_[np.ix_(order, order)],
        "mu": best.means_.ravel()[order],
        "sd": np.sqrt(best.covars_.reshape(n_states, -1)[:, 0])[order],
    }


def filter_probs(params, x):
    """Forward recursion. Row t = P(state_t | x_0..x_t). Uses no future observation."""
    x = np.asarray(x, dtype=float)
    K = len(params["pi"])
    b = np.stack([norm.pdf(x, params["mu"][k], params["sd"][k]) for k in range(K)], axis=1)
    out = np.empty((len(x), K))
    alpha = params["pi"] * b[0]
    out[0] = alpha / alpha.sum()
    for t in range(1, len(x)):
        alpha = (out[t - 1] @ params["A"]) * b[t]
        s = alpha.sum()
        out[t] = alpha / s if s > 0 else out[t - 1]
    return out
