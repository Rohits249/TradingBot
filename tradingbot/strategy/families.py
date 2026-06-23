"""Parameterized strategy families for broad search.

Each family is a function `fn(df_raw, cfg, params)` returning a DataFrame with the
columns the engine requires (open/high/low/close/volume + ema_fast/ema_slow/vwap/
vol_ma + entry_signal/exit_signal). Each family declares a parameter grid; the
search harness enumerates `grid` × tickers × intervals.
"""
from __future__ import annotations

import itertools
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from ..config import Config
from .indicators import ema, session_vwap, volume_sma

StratFn = Callable[[pd.DataFrame, Config, dict], pd.DataFrame]


def _base_cols(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Populate the indicator columns the engine always expects."""
    out = df.copy()
    out["ema_fast"] = ema(out["close"], cfg.ema_fast)
    out["ema_slow"] = ema(out["close"], cfg.ema_slow)
    out["vol_ma"] = volume_sma(out["volume"], cfg.vol_ma)
    out["vwap"] = session_vwap(out)
    return out


def _finalize(out: pd.DataFrame, entry: pd.Series, exit_: pd.Series) -> pd.DataFrame:
    out["entry_signal"] = entry.fillna(False).astype(bool)
    out["exit_signal"] = exit_.fillna(False).astype(bool)
    out["cross_up"] = out["entry_signal"]
    out["cross_dn"] = out["exit_signal"]
    return out


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _rsi(series: pd.Series, length: int) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    dn = (-delta).clip(lower=0)
    au = up.ewm(alpha=1 / length, adjust=False).mean()
    ad = dn.ewm(alpha=1 / length, adjust=False).mean()
    rs = au / ad.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def _apply_trend_filter(entry: pd.Series, close: pd.Series, p: dict) -> pd.Series:
    """Gate long entries on a long-term trend regime.

    p["trend_filter"] in {"none", "above_sma100", "above_sma200"}. Strategies
    can ignore this by not reading the key (back-compat for grid sweeps).
    """
    tf = p.get("trend_filter", "none")
    if tf == "above_sma100":
        sma = close.rolling(100, min_periods=100).mean()
        return entry & (close > sma)
    if tf == "above_sma200":
        sma = close.rolling(200, min_periods=200).mean()
        return entry & (close > sma)
    return entry


# --------------------------- Families --------------------------- #


def fam_ema_cross(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = ema(out["close"], p["fast"])
    out["ema_slow"] = ema(out["close"], p["slow"])
    out["vol_ma"] = volume_sma(out["volume"], cfg.vol_ma)
    out["vwap"] = session_vwap(out)

    f, s = out["ema_fast"], out["ema_slow"]
    cross_up = (f.shift(1) <= s.shift(1)) & (f > s)
    cross_dn = (f.shift(1) >= s.shift(1)) & (f < s)
    entry = cross_up & (out["close"] > f) & (out["close"] > s)
    if p["vwap_filter"]:
        entry = entry & (out["close"] > out["vwap"])
    if p["vol_filter"]:
        entry = entry & (out["volume"] > out["vol_ma"])
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, cross_dn & (out["close"] < f))


def fam_donchian(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    n = p["lookback"]
    nx = p["exit_lookback"]
    upper = out["high"].shift(1).rolling(n).max()
    lower = out["low"].shift(1).rolling(nx).min()
    entry = out["close"] > upper
    exit_ = out["close"] < lower
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_bb_revert(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    n, k = p["period"], p["std_mult"]
    mid = out["close"].rolling(n).mean()
    std = out["close"].rolling(n).std()
    lower = mid - k * std
    entry = (out["close"].shift(1) < lower.shift(1)) & (out["close"] > out["close"].shift(1))
    exit_ = out["close"] > mid
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_bb_breakout(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    n, k = p["period"], p["std_mult"]
    mid = out["close"].rolling(n).mean()
    std = out["close"].rolling(n).std()
    upper = mid + k * std
    entry = (out["close"] > upper) & (out["close"].shift(1) <= upper.shift(1))
    exit_ = out["close"] < mid
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_vwap_revert(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    stretch = p["stretch_pct"]
    prev_close = out["close"].shift(1)
    cond = prev_close < out["vwap"].shift(1) * (1 - stretch)
    turn = out["close"] > prev_close
    entry = cond & turn
    if p["exit_mode"] == "midline":
        # exit when above vwap by half the stretch
        exit_ = out["close"] > out["vwap"] * (1 + stretch / 2)
    else:
        exit_ = out["close"] > out["vwap"]
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_rsi2(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    rsi = _rsi(out["close"], p["rsi_period"])
    ema200 = out["close"].ewm(span=200, adjust=False).mean()
    uptrend = out["close"] > ema200
    entry = uptrend & (rsi < p["oversold"]) & (out["close"] > out["close"].shift(1))
    exit_ = rsi > p["overbought_exit"]
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_macd_cross(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    fast = ema(out["close"], p["fast"])
    slow = ema(out["close"], p["slow"])
    macd = fast - slow
    sig = ema(macd, p["signal"])
    cross_up = (macd.shift(1) <= sig.shift(1)) & (macd > sig)
    cross_dn = (macd.shift(1) >= sig.shift(1)) & (macd < sig)
    ema200 = out["close"].ewm(span=200, adjust=False).mean()
    entry = cross_up & (out["close"] > ema200)
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, cross_dn)


def fam_keltner_breakout(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    mid = ema(out["close"], 20)
    atr = _atr(out, 14)
    upper = mid + p["atr_mult"] * atr
    entry = (out["close"] > upper) & (out["close"].shift(1) <= upper.shift(1))
    exit_ = out["close"] < mid
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_supertrend(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    out = _base_cols(df, cfg)
    atr = _atr(out, p["atr_period"])
    mid = (out["high"] + out["low"]) / 2
    upper = mid + p["mult"] * atr
    lower = mid - p["mult"] * atr
    # simplified: long when close crosses above upper, exit when close < lower
    entry = (out["close"] > upper) & (out["close"].shift(1) <= upper.shift(1))
    exit_ = out["close"] < lower
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_tod_momentum(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Time-of-day late-session momentum: enter at hhmm if close > vwap, exit EOD."""
    out = _base_cols(df, cfg)
    local = out.index.tz_convert("America/New_York")
    minutes = pd.Series(local.hour * 60 + local.minute, index=out.index)
    hh, mm = map(int, p["entry_hhmm"].split(":"))
    target = hh * 60 + mm
    at_entry = minutes == target  # exact bar (works on 5m/15m/1h grids)
    cond = at_entry
    if p["above_vwap"]:
        cond = cond & (out["close"] > out["vwap"])
    entry = cond
    # exit signal not needed — engine flattens EOD; but emit signal at last bar of day
    eod_bar = minutes == (15 * 60 + 55)
    return _finalize(out, entry, eod_bar)


def fam_orb(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Opening range breakout — first N minutes high; entry on break after."""
    out = _base_cols(df, cfg)
    local = out.index.tz_convert("America/New_York")
    day = pd.Series(local.normalize(), index=out.index)
    minutes = pd.Series(local.hour * 60 + local.minute, index=out.index)
    or_end = 9 * 60 + 30 + p["minutes"]
    opening = minutes < or_end
    or_high = out["high"].where(opening).groupby(day).cummax().ffill()
    after = minutes >= or_end
    breakout = (out["close"] > or_high) & (out["close"].shift(1) <= or_high.shift(1))
    entry = after & breakout
    exit_ = out["close"] < out["ema_fast"]
    return _finalize(out, entry, exit_)


# --- New families (structurally different alpha priors) ----------------------
# These are designed to test edges *outside* the moving-average / breakout
# family. Each has published or empirically plausible support; OOS gate decides.


def fam_ibs_oversold(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Internal Bar Strength mean-reversion (Connors).

    IBS = (close - low) / (high - low). Low IBS = close near low of bar.
    Long when IBS < threshold AND price in long-term uptrend. Exit after
    `hold_bars` bars or on close above SMA(exit_sma).
    Works best on daily bars for liquid ETFs.
    """
    out = _base_cols(df, cfg)
    rng = (out["high"] - out["low"]).replace(0, np.nan)
    ibs = ((out["close"] - out["low"]) / rng).fillna(0.5)
    sma_long = out["close"].rolling(p["trend_len"], min_periods=p["trend_len"]).mean()
    entry = (ibs < p["ibs_threshold"]) & (out["close"] > sma_long)
    entry = _apply_trend_filter(entry, out["close"], p)
    exit_sma = out["close"].rolling(p["exit_sma"], min_periods=p["exit_sma"]).mean()
    exit_ = out["close"] > exit_sma
    return _finalize(out, entry, exit_)


def fam_nr7_breakout(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Crabel NR7: today's range is the narrowest of the last 7 bars → next-bar breakout.

    Premise: volatility contraction precedes expansion. Long on close above
    today's high, exit on close below today's low or after `max_hold` bars.
    """
    out = _base_cols(df, cfg)
    rng = out["high"] - out["low"]
    n = p["lookback"]
    is_narrowest = rng == rng.rolling(n, min_periods=n).min()
    # Use signal bar's high as trigger; entry fires when next bar closes above
    trigger_hi = out["high"].where(is_narrowest).ffill(limit=p["max_wait"])
    trigger_lo = out["low"].where(is_narrowest).ffill(limit=p["max_wait"])
    entry = (out["close"] > trigger_hi) & (out["close"].shift(1) <= trigger_hi.shift(1))
    entry = _apply_trend_filter(entry, out["close"], p)
    exit_ = out["close"] < trigger_lo
    return _finalize(out, entry, exit_)


def fam_gap_fade(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Fade large overnight gap-downs intraday.

    On daily bars: if today's open gaps DOWN > gap_pct vs prev close AND
    prev bar was up, long at today's open (engine fills next bar open),
    exit on close above prev close or after `max_hold` bars.
    Premise: liquidity-driven overnight gaps mean-revert during US session.
    """
    out = _base_cols(df, cfg)
    prev_close = out["close"].shift(1)
    gap = (out["open"] - prev_close) / prev_close
    entry = (gap < -p["gap_pct"]) & (prev_close > prev_close.shift(1))
    entry = _apply_trend_filter(entry, out["close"], p)
    exit_ = out["close"] > prev_close
    return _finalize(out, entry, exit_)


def fam_connors_rsi2(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Connors 2-period RSI pullback in uptrend.

    Classic: SPX/ETF long when RSI(2) < threshold AND close > SMA(200).
    Exit when close > SMA(short). Originally daily-bar; daily here.
    """
    out = _base_cols(df, cfg)
    r2 = _rsi(out["close"], p["rsi_period"])
    sma200 = out["close"].rolling(200, min_periods=200).mean()
    entry = (r2 < p["oversold"]) & (out["close"] > sma200)
    exit_sma = out["close"].rolling(p["exit_sma"], min_periods=p["exit_sma"]).mean()
    exit_ = out["close"] > exit_sma
    return _finalize(out, entry, exit_)


def fam_turn_of_month(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Turn-of-month seasonality.

    Long in the last `days_before` trading days of month and first `days_after`
    trading days of next month. Documented academic anomaly (Lakonishok-Smidt,
    Ariel). Daily bars.
    """
    out = _base_cols(df, cfg)
    idx = out.index
    # day_of_month using local NY date
    local = idx.tz_convert("America/New_York")
    dom = local.day
    # Approximate "last N trading days of month" by month-end calendar threshold
    # and "first N trading days" by start.
    last_day = pd.Series(local.days_in_month, index=idx)
    in_end = pd.Series(dom, index=idx) >= (last_day - (p["days_before"] - 1))
    in_start = pd.Series(dom, index=idx) <= p["days_after"]
    inside = in_end | in_start
    entry = inside & (~inside.shift(1).fillna(False))   # rising edge
    exit_ = (~inside) & inside.shift(1).fillna(False)   # falling edge
    entry = _apply_trend_filter(entry, out["close"], p)
    return _finalize(out, entry, exit_)


def fam_elliott_wave_fib(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Quant proxy for Elliott Wave / Fibonacci retracement entries.

    Approach (deterministic, no subjective wave labeling):
      1. Detect ZigZag pivots using a `zigzag_pct` reversal threshold.
      2. Track the latest confirmed swing low (L) and swing high (H) where L < H.
         The L->H leg is treated as a putative impulse.
      3. Long entry: price retraces to the [fib_low, fib_high] band of L->H
         (e.g. 0.382-0.618) AND closes back up off the band (confirmation bar).
      4. Exit: price makes a new high above H (target met) OR price closes
         below L (structural invalidation).
    Daily bars only.
    """
    out = _base_cols(df, cfg)
    n = len(out)
    high = out["high"].to_numpy()
    low = out["low"].to_numpy()

    thr = float(p["zigzag_pct"])         # e.g. 0.05 = 5%
    fib_lo = float(p["fib_low"])         # e.g. 0.382
    fib_hi = float(p["fib_high"])        # e.g. 0.618

    # ZigZag: streaming high/low tracker that emits a pivot on threshold reversal
    direction = 0  # 0=unknown, +1=going up, -1=going down
    swing_lo = np.nan      # most recent confirmed swing low price
    swing_hi = np.nan      # most recent confirmed swing high price (after swing_lo)
    swing_lo_arr = np.full(n, np.nan)
    swing_hi_arr = np.full(n, np.nan)
    running_hi = high[0]
    running_lo = low[0]
    for i in range(n):
        h = high[i]
        lo = low[i]
        if h > running_hi:
            running_hi = h
        if lo < running_lo:
            running_lo = lo
        if direction >= 0:
            # uptrending; look for a reversal down by `thr`
            if lo <= running_hi * (1.0 - thr):
                # confirm swing high
                swing_hi = running_hi
                direction = -1
                running_lo = lo
        if direction <= 0:
            if h >= running_lo * (1.0 + thr):
                swing_lo = running_lo
                direction = 1
                running_hi = h
        swing_lo_arr[i] = swing_lo
        swing_hi_arr[i] = swing_hi

    s_lo = pd.Series(swing_lo_arr, index=out.index)
    s_hi = pd.Series(swing_hi_arr, index=out.index)
    leg = s_hi - s_lo
    in_impulse = (leg > 0) & s_lo.notna() & s_hi.notna()
    fib_band_hi = s_hi - leg * fib_lo    # shallow retrace (close to high)
    fib_band_lo = s_hi - leg * fib_hi    # deep retrace (close to low)
    # Entry: prior bar dipped into band, current bar closed back above band low
    prev_low = out["low"].shift(1)
    prev_close = out["close"].shift(1)
    dipped = (prev_low <= fib_band_hi) & (prev_low >= fib_band_lo)
    confirmed = (out["close"] > prev_close) & (out["close"] > fib_band_lo)
    entry = in_impulse & dipped & confirmed
    entry = _apply_trend_filter(entry, out["close"], p)
    # Exit: new high above stored swing_hi (target) OR close below swing_lo (stop)
    exit_ = (out["close"] > s_hi) | (out["close"] < s_lo)
    return _finalize(out, entry, exit_)


def fam_overnight_drift(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Close-to-open overnight drift.

    Daily bars. Filter: long every bar where last `n` overnight returns
    average positive AND we're in long-term uptrend. Exit next bar.
    Tests the well-documented C2O positive drift on equity indices.
    """
    out = _base_cols(df, cfg)
    c2o = (out["open"] - out["close"].shift(1)) / out["close"].shift(1)  # overnight
    avg_overnight = c2o.rolling(p["lookback"], min_periods=p["lookback"]).mean()
    sma_long = out["close"].rolling(p["trend_len"], min_periods=p["trend_len"]).mean()
    entry = (avg_overnight > 0) & (out["close"] > sma_long)
    entry = _apply_trend_filter(entry, out["close"], p)
    # Exit every bar — engine holds open→open so this is effectively daily reset
    exit_ = pd.Series(True, index=out.index)
    return _finalize(out, entry, exit_)


def fam_long_horizon_momentum(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Classical 3-12 month time-series momentum on daily bars.

    Long if past `mom_lookback` total return > `mom_threshold` AND price above
    `trend_len` SMA. Exit when momentum flips negative or price < SMA.
    """
    out = _base_cols(df, cfg)
    n = p["mom_lookback"]
    past = out["close"].shift(n)
    mom = (out["close"] - past) / past
    sma_long = out["close"].rolling(p["trend_len"], min_periods=p["trend_len"]).mean()
    entry = (mom > p["mom_threshold"]) & (out["close"] > sma_long)
    entry = _apply_trend_filter(entry, out["close"], p)
    exit_ = (mom <= 0) | (out["close"] < sma_long)
    return _finalize(out, entry, exit_)


def fam_vol_regime_dip(df: pd.DataFrame, cfg: Config, p: dict) -> pd.DataFrame:
    """Buy-the-dip only during vol-spike regimes.

    Entry requires (a) 20d realized vol > k * its 90d average ("fear"),
    (b) close < (1 - drop_pct) * rolling N-day high, (c) price > long SMA
    (still in secular uptrend). Exit when close > rolling N-day high * exit_frac
    OR vol regime normalizes.
    """
    out = _base_cols(df, cfg)
    rets = out["close"].pct_change()
    rv_short = rets.rolling(p["rv_short"], min_periods=p["rv_short"]).std()
    rv_long = rv_short.rolling(p["rv_long"], min_periods=p["rv_long"]).mean()
    vol_spike = rv_short > (p["vol_mult"] * rv_long)
    n_hi = p["high_lookback"]
    roll_hi = out["close"].rolling(n_hi, min_periods=n_hi).max()
    dipped = out["close"] < (1.0 - p["drop_pct"]) * roll_hi
    sma_long = out["close"].rolling(p["trend_len"], min_periods=p["trend_len"]).mean()
    in_uptrend = out["close"] > sma_long
    entry = vol_spike & dipped & in_uptrend
    entry = _apply_trend_filter(entry, out["close"], p)
    exit_ = (out["close"] > p["exit_frac"] * roll_hi) | (~vol_spike)
    return _finalize(out, entry, exit_)


# --------------------------- Registry --------------------------- #


def _grid(d: dict) -> list[dict]:
    keys = list(d.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(d[k] for k in keys))]


FAMILIES: dict[str, dict] = {
    "ema_cross": {
        "fn": fam_ema_cross,
        "grid": _grid({
            "fast": [5, 8, 9, 13, 21],
            "slow": [20, 34, 55],
            "vwap_filter": [True, False],
            "vol_filter": [True, False],
        }),
        "intervals": ["5m", "15m", "1h"],
    },
    "donchian": {
        "fn": fam_donchian,
        "grid": _grid({"lookback": [10, 20, 40, 60], "exit_lookback": [5, 10, 20]}),
        "intervals": ["5m", "15m", "1h"],
    },
    "bb_revert": {
        "fn": fam_bb_revert,
        "grid": _grid({"period": [10, 20, 30], "std_mult": [1.5, 2.0, 2.5]}),
        "intervals": ["5m", "15m", "1h"],
    },
    "bb_breakout": {
        "fn": fam_bb_breakout,
        "grid": _grid({"period": [10, 20, 30], "std_mult": [1.5, 2.0, 2.5]}),
        "intervals": ["5m", "15m", "1h"],
    },
    "vwap_revert": {
        "fn": fam_vwap_revert,
        "grid": _grid({
            "stretch_pct": [0.003, 0.005, 0.008, 0.012],
            "exit_mode": ["above_vwap", "midline"],
        }),
        "intervals": ["5m", "15m", "1h"],
    },
    "rsi2": {
        "fn": fam_rsi2,
        "grid": _grid({
            "rsi_period": [2, 3, 5],
            "oversold": [5, 10, 15, 20],
            "overbought_exit": [50, 70, 80],
        }),
        "intervals": ["5m", "15m", "1h"],
    },
    "macd_cross": {
        "fn": fam_macd_cross,
        "grid": [
            {"fast": 12, "slow": 26, "signal": 9},
            {"fast": 5, "slow": 35, "signal": 5},
            {"fast": 8, "slow": 21, "signal": 9},
        ],
        "intervals": ["5m", "15m", "1h"],
    },
    "keltner_breakout": {
        "fn": fam_keltner_breakout,
        "grid": _grid({"atr_mult": [1.0, 1.5, 2.0, 2.5]}),
        "intervals": ["5m", "15m", "1h"],
    },
    "supertrend": {
        "fn": fam_supertrend,
        "grid": _grid({"atr_period": [10, 14, 20], "mult": [2.0, 3.0]}),
        "intervals": ["5m", "15m", "1h"],
    },
    "tod_momentum": {
        "fn": fam_tod_momentum,
        "grid": _grid({
            "entry_hhmm": ["14:00", "14:30", "15:00"],
            "above_vwap": [True, False],
        }),
        "intervals": ["5m", "15m"],
    },
    "orb": {
        "fn": fam_orb,
        "grid": _grid({"minutes": [15, 30, 60]}),
        "intervals": ["5m", "15m"],
    },
    "ibs_oversold": {
        "fn": fam_ibs_oversold,
        "grid": _grid({
            "ibs_threshold": [0.1, 0.2, 0.3],
            "trend_len": [50, 100, 200],
            "exit_sma": [3, 5, 10],
        }),
        "intervals": ["1d"],
    },
    "nr7_breakout": {
        "fn": fam_nr7_breakout,
        "grid": _grid({
            "lookback": [7, 10, 14],
            "max_wait": [1, 2, 3],
        }),
        "intervals": ["1d"],
    },
    "gap_fade": {
        "fn": fam_gap_fade,
        "grid": _grid({"gap_pct": [0.005, 0.01, 0.015, 0.02]}),
        "intervals": ["1d"],
    },
    "connors_rsi2": {
        "fn": fam_connors_rsi2,
        "grid": _grid({
            "rsi_period": [2, 3],
            "oversold": [5, 10, 15],
            "exit_sma": [3, 5, 10],
        }),
        "intervals": ["1d"],
    },
    "turn_of_month": {
        "fn": fam_turn_of_month,
        "grid": _grid({
            "days_before": [2, 3, 4],
            "days_after": [1, 2, 3],
        }),
        "intervals": ["1d"],
    },
    "overnight_drift": {
        "fn": fam_overnight_drift,
        "grid": _grid({
            "lookback": [5, 10, 20],
            "trend_len": [100, 200],
        }),
        "intervals": ["1d"],
    },
    "elliott_wave_fib": {
        "fn": fam_elliott_wave_fib,
        "grid": _grid({
            "zigzag_pct": [0.03, 0.05, 0.08],
            "fib_low": [0.382],
            "fib_high": [0.618, 0.786],
        }),
        "intervals": ["1d"],
    },
    "long_horizon_momentum": {
        "fn": fam_long_horizon_momentum,
        "grid": _grid({
            "mom_lookback": [60, 120, 180, 252],
            "mom_threshold": [0.0, 0.05, 0.10],
            "trend_len": [100, 200],
        }),
        "intervals": ["1d"],
    },
    "vol_regime_dip": {
        "fn": fam_vol_regime_dip,
        "grid": _grid({
            "rv_short": [20],
            "rv_long": [90],
            "vol_mult": [1.2, 1.5, 2.0],
            "high_lookback": [20, 40, 60],
            "drop_pct": [0.03, 0.05, 0.08],
            "trend_len": [100, 200],
            "exit_frac": [0.98, 1.0],
        }),
        "intervals": ["1d"],
    },
}


def iter_all_strategies() -> Iterator[tuple[str, dict, StratFn, list[str]]]:
    for name, spec in FAMILIES.items():
        fn = spec["fn"]
        intervals = spec["intervals"]
        for params in spec["grid"]:
            yield name, params, fn, intervals


def count_combos() -> int:
    return sum(len(spec["grid"]) * len(spec["intervals"]) for spec in FAMILIES.values())
