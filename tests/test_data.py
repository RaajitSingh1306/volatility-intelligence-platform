from datetime import datetime, timezone, timedelta

import pandas as pd

from data import drop_open_session


def _df(tz=None):
    idx = pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-30"])
    if tz:
        idx = idx.tz_localize(tz)
    return pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=idx)


def _ist(h):
    return datetime(2026, 11, 30, h, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def test_open_session_bar_is_dropped_before_16_ist():
    out = drop_open_session(_df(), _ist(11))
    assert list(out["Close"]) == [1.0, 2.0]


def test_finished_session_bar_is_kept_from_16_ist():
    out = drop_open_session(_df(), _ist(16))
    assert list(out["Close"]) == [1.0, 2.0, 3.0]


def test_tz_aware_index_is_handled():
    out = drop_open_session(_df("Asia/Kolkata"), _ist(11))
    assert list(out["Close"]) == [1.0, 2.0]


def test_earlier_bars_are_never_dropped():
    out = drop_open_session(_df(), _ist(9))
    assert len(out) == 2
