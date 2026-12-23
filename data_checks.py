"""Sanity checks and cleaning for downloaded OHLC data."""
import numpy as np

REQUIRED = ["Open", "High", "Low", "Close"]


def validate_ohlc(df):
    """Validate and clean OHLC bars.

    Drops duplicate timestamps and impossible bars (non-positive, missing, or
    inconsistent High/Low/Open/Close). Raises ValueError if required columns are
    missing, fewer than 1500 valid rows remain, or any daily log move exceeds 0.25.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Cleaned DataFrame sorted by date and a summary report dict.
    """
    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        raise ValueError("missing columns: %s" % missing)
    report = {"rows_in": int(len(df))}
    clean_df = df[~df.index.duplicated(keep="last")].sort_index()
    report["duplicate_dates_dropped"] = int(len(df) - len(clean_df))
    valid_mask = (clean_df[REQUIRED] > 0).all(axis=1) & clean_df[REQUIRED].notna().all(axis=1)
    valid_mask &= (clean_df["High"] > clean_df["Low"]) & (
        clean_df["High"] >= clean_df[["Open", "Close"]].max(axis=1) * (1 - 1e-9)
    )
    valid_mask &= clean_df["Low"] <= clean_df[["Open", "Close"]].min(axis=1) * (1 + 1e-9)
    report["bad_bars_dropped"] = int((~valid_mask).sum())
    report["bad_bar_dates"] = [str(ts.date()) for ts in clean_df.index[~valid_mask]][:20]
    clean_df = clean_df[valid_mask]
    if len(clean_df) < 1500:
        raise ValueError("too few valid rows: %d" % len(clean_df))
    gaps = clean_df.index.to_series().diff().dt.days.dropna()
    report["max_gap_days"] = int(gaps.max())
    abs_log_return = np.log(clean_df["Close"]).diff().abs()
    report["max_abs_daily_log_return"] = round(float(abs_log_return.max()), 4)
    if abs_log_return.max() > 0.25:
        raise ValueError("implausible daily move %.2f" % abs_log_return.max())
    report["rows_out"] = int(len(clean_df))
    report["first_date"] = str(clean_df.index[0].date())
    report["last_date"] = str(clean_df.index[-1].date())
    return clean_df, report
