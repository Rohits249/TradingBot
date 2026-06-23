"""Library of long-only intraday signal generators.

Each generator takes raw OHLCV bars + Config and returns a DataFrame with the
columns the backtest engine requires (ema_fast, ema_slow, vwap, vol_ma,
entry_signal, exit_signal). The shared engine handles sizing, stops, EOD flat,
cooldowns, and trade caps, so strategies only need to decide WHEN to enter and
WHEN to flatten on a signal.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..config import Config
from .indicators import with_indicators
from .rules import compute_signals as ema_vwap_signals

SignalFn = Callable[[pd.DataFrame, Config], pd.DataFrame]


def _rsi(series: pd.Series, length: int) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    dn = (-delta).clip(lower=0)
    au = up.ewm(alpha=1 / length, adjust=False).mean()
    ad = dn.ewm(alpha=1 / length, adjust=False).mean()
    rs = au / ad.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def _base(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return with_indicators(df, cfg.ema_fast, cfg.ema_slow, cfg.vol_ma)


# 1. Baseline — EMA fast/slow cross + VWAP trend + vol confirm (current spec).
def strat_ema_vwap(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return ema_vwap_signals(_base(df, cfg), cfg)


# 2. Opening Range Breakout — first 30 min high/low; trade breakouts after.
def strat_orb30(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = _base(df, cfg)
    local = out.index.tz_convert("America/New_York")
    day = pd.Series(local.normalize(), index=out.index)
    minutes = pd.Series(local.hour * 60 + local.minute, index=out.index)

    opening = minutes < (9 * 60 + 60)  # 09:30..10:00 (first 6 bars)
    or_high = out["high"].where(opening).groupby(day).cummax().ffill()
    after_or = minutes >= (10 * 60)
    breakout = (out["close"] > or_high) & (out["close"].shift(1) <= or_high.shift(1))

    out["entry_signal"] = (after_or & breakout).fillna(False)
    out["exit_signal"] = (out["close"] < out["ema_fast"]).fillna(False)
    out["cross_up"] = out["entry_signal"]
    out["cross_dn"] = out["exit_signal"]
    return out


# 3. VWAP mean-reversion — stretched below VWAP then turn up.
def strat_vwap_revert(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = _base(df, cfg)
    stretch_pct = 0.005  # 0.5% below VWAP
    prev_close = out["close"].shift(1)
    prev_stretched = prev_close < out["vwap"].shift(1) * (1 - stretch_pct)
    turn_up = out["close"] > prev_close
    out["entry_signal"] = (prev_stretched & turn_up).fillna(False)
    out["exit_signal"] = (out["close"] > out["vwap"]).fillna(False)
    out["cross_up"] = out["entry_signal"]
    out["cross_dn"] = out["exit_signal"]
    return out


# 4. Donchian breakout — close above rolling 20-bar high (excluding current).
def strat_donchian20(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = _base(df, cfg)
    n = 20
    upper = out["high"].shift(1).rolling(n).max()
    out["entry_signal"] = (out["close"] > upper).fillna(False)
    out["exit_signal"] = (out["close"] < out["ema_fast"]).fillna(False)
    out["cross_up"] = out["entry_signal"]
    out["cross_dn"] = out["exit_signal"]
    return out


# 5. RSI(2) pullback in uptrend — Larry Connors style.
def strat_rsi2(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = _base(df, cfg)
    ema_long = out["close"].ewm(span=200, adjust=False).mean()
    rsi2 = _rsi(out["close"], 2)
    uptrend = out["close"] > ema_long
    out["entry_signal"] = (uptrend & (rsi2 < 10) & (out["close"] > out["close"].shift(1))).fillna(False)
    out["exit_signal"] = (rsi2 > 70).fillna(False)
    out["cross_up"] = out["entry_signal"]
    out["cross_dn"] = out["exit_signal"]
    return out


# 6. Inside-bar breakout — prior bar inside bar-before, then break prior high.
def strat_inside_bar(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = _base(df, cfg)
    h1, l1 = out["high"].shift(1), out["low"].shift(1)
    h2, l2 = out["high"].shift(2), out["low"].shift(2)
    inside = (h1 < h2) & (l1 > l2)
    out["entry_signal"] = (inside & (out["close"] > h1)).fillna(False)
    out["exit_signal"] = (out["close"] < out["ema_fast"]).fillna(False)
    out["cross_up"] = out["entry_signal"]
    out["cross_dn"] = out["exit_signal"]
    return out


REGISTRY: dict[str, SignalFn] = {
    "ema_vwap": strat_ema_vwap,
    "orb30": strat_orb30,
    "vwap_revert": strat_vwap_revert,
    "donchian20": strat_donchian20,
    "rsi2": strat_rsi2,
    "inside_bar": strat_inside_bar,
}
