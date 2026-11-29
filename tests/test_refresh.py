"""Tests for data validation and the latest forecast. Synthetic data is used for tests only."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_checks import validate_ohlc  # noqa: E402
from forecast import latest_forecast  # noqa: E402
from test_forecast import synthetic_ohlc  # noqa: E402


def test_validate_drops_bad_bars_and_duplicates():
    df = synthetic_ohlc(n=1600)
    df.iloc[10, df.columns.get_loc("High")] = df.iloc[10]["Low"]          # zero range
    df.iloc[20, df.columns.get_loc("Close")] = df.iloc[20]["High"] * 1.5  # close above high
    dup = df.iloc[[30]]
    d, rep = validate_ohlc(__import__("pandas").concat([df, dup]))
    assert rep["duplicate_dates_dropped"] == 1 and rep["bad_bars_dropped"] == 2
    assert len(d) == 1598


def test_validate_rejects_short_or_wild_data():
    with pytest.raises(ValueError):
        validate_ohlc(synthetic_ohlc(n=300))
    df = synthetic_ohlc(n=1600)
    df.iloc[800:, :] = df.iloc[800:, :] * 2.0
    with pytest.raises(ValueError):
        validate_ohlc(df)


def test_latest_forecast_is_sane():
    out = latest_forecast(synthetic_ohlc(n=900))
    for k in ("har_vol_ann", "garch_vol_ann", "realized_5d_vol_ann", "realized_22d_vol_ann"):
        assert np.isfinite(out[k]) and 0.01 < out[k] < 5.0, k
    assert 0.0 <= out["p_high_regime"] <= 1.0
    assert out["regime"] in ("low-vol", "high-vol")
