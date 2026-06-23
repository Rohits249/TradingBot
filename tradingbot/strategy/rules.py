"""Pure signal logic. No I/O, no broker calls. Returns boolean signal columns so this
is easy to unit-test and to reuse for both backtest and live trading."""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from ..config import Config


def _parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _in_no_trade_window(idx: pd.DatetimeIndex, window: tuple[str, str]) -> pd.Series:
    start = _parse_hhmm(window[0])
    end = _parse_hhmm(window[1])
    local = idx.tz_convert("America/New_York").time
    arr = np.fromiter(((t >= start) and (t < end) for t in local), dtype=bool, count=len(idx))
    return pd.Series(arr, index=idx)


def compute_signals(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add boolean columns: cross_up, cross_dn, entry_signal, exit_signal.

    Signals are evaluated at bar close. Actual execution happens at the NEXT bar's open
    — that mapping is the backtest engine's responsibility, not this function's.
    """
    f, s = df["ema_fast"], df["ema_slow"]
    f_prev, s_prev = f.shift(1), s.shift(1)

    cross_up = (f_prev <= s_prev) & (f > s)
    cross_dn = (f_prev >= s_prev) & (f < s)

    # Pre-trade filters
    no_trade = _in_no_trade_window(df.index, cfg.no_trade_window_et)
    trend_ok = df["close"] > df["vwap"]
    bar_range_ok = (df["high"] - df["low"]) / df["close"] > cfg.min_bar_range_pct
    chase_ok = df["close"] <= df["ema_slow"] * (1.0 + cfg.chase_max_pct_from_ema20)

    # Volume: current OR previous bar above VOL_50
    if cfg.vol_filter:
        vol_ok = (df["volume"] > df["vol_ma"]) | (df["volume"].shift(1) > df["vol_ma"].shift(1))
    else:
        vol_ok = pd.Series(True, index=df.index)

    # Close confirm
    close_above_emas = (df["close"] > df["ema_fast"]) & (df["close"] > df["ema_slow"])
    close_below_emas = (df["close"] < df["ema_fast"]) & (df["close"] < df["ema_slow"])

    entry_signal = (
        cross_up
        & close_above_emas
        & vol_ok
        & ~no_trade
        & trend_ok
        & bar_range_ok
        & chase_ok
    )

    exit_signal = cross_dn & close_below_emas

    out = df.copy()
    out["cross_up"] = cross_up.fillna(False)
    out["cross_dn"] = cross_dn.fillna(False)
    out["entry_signal"] = entry_signal.fillna(False)
    out["exit_signal"] = exit_signal.fillna(False)
    return out


def swing_low_stop(df: pd.DataFrame, idx: int, lookback: int, buffer: float) -> float:
    """Stop price = min(Low) over lookback bars inclusive of trigger - buffer."""
    start = max(0, idx - lookback + 1)
    window_low = df["low"].iloc[start : idx + 1].min()
    return float(window_low - buffer)
