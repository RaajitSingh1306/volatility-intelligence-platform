"""Causal (filtered) volatility regimes.

A 2-state Gaussian HMM on log 5-day-mean variance. Parameters are fitted on a past window only;
the state probability at day t comes from the forward (filtering) recursion, which uses data up
to day t and nothing later. This replaces the full-sample Viterbi labels of the old pipeline.
"""
import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm


def fit_hmm(obs, n_states=2, seed=0):
    """Fit a Gaussian HMM on a 1-D observation array using 5 EM restarts.

    States are ordered by ascending emission mean so state 0 is always low-vol.
    """
    obs_col = np.asarray(obs, dtype=float).reshape(-1, 1)
    best_model, best_log_lik = None, -np.inf
    for restart_idx in range(5):  # a few restarts: EM is local
        model = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=200,
                            tol=1e-4, random_state=seed + restart_idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model.fit(obs_col)
                log_lik = model.score(obs_col)
            except Exception:
                continue
        if np.isfinite(log_lik) and log_lik > best_log_lik:
            best_model, best_log_lik = model, log_lik
    if best_model is None:
        raise RuntimeError("HMM fit failed")
    order = np.argsort(best_model.means_.ravel())
    return {
        "pi": best_model.startprob_[order],
        "A": best_model.transmat_[np.ix_(order, order)],
        "mu": best_model.means_.ravel()[order],
        "sd": np.sqrt(best_model.covars_.reshape(n_states, -1)[:, 0])[order],
    }


def filter_probs(params, obs):
    """Forward recursion returning P(state_t | obs_0..obs_t) with no future data."""
    obs_arr = np.asarray(obs, dtype=float)
    n_states = len(params["pi"])
    emissions = np.stack(
        [norm.pdf(obs_arr, params["mu"][state], params["sd"][state]) for state in range(n_states)],
        axis=1,
    )
    probs = np.empty((len(obs_arr), n_states))
    alpha = params["pi"] * emissions[0]
    probs[0] = alpha / alpha.sum()
    for t in range(1, len(obs_arr)):
        alpha = (probs[t - 1] @ params["A"]) * emissions[t]
        prob_sum = alpha.sum()
        probs[t] = alpha / prob_sum if prob_sum > 0 else probs[t - 1]
    return probs
