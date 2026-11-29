"""Sanity checks and cleaning for downloaded OHLC data."""
import numpy as np
import pandas as pd

REQUIRED = ["Open", "High", "Low", "Close"]


def validate_ohlc(df):
    """Return (clean_df, report). Drops impossible bars; raises if the frame is unusable."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("missing columns: %s" % missing)
    report = {"rows_in": int(len(df))}
    d = df[~df.index.duplicated(keep="last")].sort_index()
    report["duplicate_dates_dropped"] = int(len(df) - len(d))
    ok = (d[REQUIRED] > 0).all(axis=1) & d[REQUIRED].notna().all(axis=1)
    ok &= (d["High"] > d["Low"]) & (d["High"] >= d[["Open", "Close"]].max(axis=1) * (1 - 1e-9))
    ok &= (d["Low"] <= d[["Open", "Close"]].min(axis=1) * (1 + 1e-9))
    report["bad_bars_dropped"] = int((~ok).sum())
    report["bad_bar_dates"] = [str(i.date()) for i in d.index[~ok]][:20]
    d = d[ok]
    if len(d) < 1500:
        raise ValueError("too few valid rows: %d" % len(d))
    gaps = d.index.to_series().diff().dt.days.dropna()
    report["max_gap_days"] = int(gaps.max())
    jump = np.log(d["Close"]).diff().abs()
    report["max_abs_daily_log_return"] = round(float(jump.max()), 4)
    if jump.max() > 0.25:
        raise ValueError("implausible daily move %.2f" % jump.max())
    report["rows_out"] = int(len(d))
    report["first_date"] = str(d.index[0].date())
    report["last_date"] = str(d.index[-1].date())
    return d, report
