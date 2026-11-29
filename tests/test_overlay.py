"""Tests for the overlay. Synthetic arrays are used for tests only, never for results."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from overlay import apply_weights, max_drawdown, stats, vol_target_weights  # noqa: E402


def test_weights_bounded_and_no_leverage():
    w = vol_target_weights(np.array([1e-8, 1e-4, 1e-2]), 0.15)
    assert ((w >= 0) & (w <= 1)).all()
    assert w[0] == 1.0 and w[2] < w[1] <= 1.0


def test_full_weight_no_cost_equals_buy_and_hold():
    r = np.array([0.01, -0.02, 0.005, 0.0])
    net, turn = apply_weights(np.ones(4), r, cost=0.002)
    assert np.allclose(net, r) and turn.sum() == 0


def test_return_uses_next_day_and_cost_reduces_return():
    r = np.array([0.0, 0.10, 0.0])
    w = np.array([0.0, 1.0, 0.0])      # decided at close, earns the NEXT entry of r
    net, _ = apply_weights(w, r, cost=0.0, rf_annual=0.0)
    assert np.allclose(net, [0.0, 0.10, 0.0])
    net_c, _ = apply_weights(w, r, cost=0.01, rf_annual=0.0)
    assert net_c.sum() < net.sum()


def test_max_drawdown():
    assert np.isclose(max_drawdown(np.array([0.1, -0.5, 0.0])), -0.5)


def test_stats_keys():
    s = stats(np.random.default_rng(0).normal(0.0005, 0.01, 500), 246)
    assert set(s) == {"ann_return", "ann_vol", "sharpe", "max_drawdown"}
