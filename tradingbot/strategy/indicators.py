"""Indicator calculations. All inputs are pandas DataFrames with a tz-aware DatetimeIndex
in America/New_York and columns: open, high, low, close, volume. Bars are RTH only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def volume_sma(volume: pd.Series, length: int) -> pd.Series:
    return volume.rolling(length, min_periods=length).mean()


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Daily-anchored VWAP using typical price. Resets each trading day."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    day = df.index.tz_convert("America/New_York").normalize()
    cum_pv = pv.groupby(day).cumsum()
    cum_v = df["volume"].groupby(day).cumsum()
    vwap = cum_pv / cum_v.replace(0, np.nan)
    return vwap


def with_indicators(
    df: pd.DataFrame, ema_fast: int = 9, ema_slow: int = 20, vol_ma: int = 50
) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = ema(out["close"], ema_fast)
    out["ema_slow"] = ema(out["close"], ema_slow)
    out["vol_ma"] = volume_sma(out["volume"], vol_ma)
    out["vwap"] = session_vwap(out)
    return out
