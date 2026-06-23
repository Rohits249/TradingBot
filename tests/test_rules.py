import numpy as np
import pandas as pd

from tradingbot.config import Config
from tradingbot.strategy.indicators import with_indicators
from tradingbot.strategy.rules import compute_signals, swing_low_stop


def _cfg(**overrides) -> Config:
    base = dict(
        ticker="TEST",
        timeframe="5min",
        timezone="America/New_York",
        ema_fast=9,
        ema_slow=20,
        vol_ma=50,
        no_trade_window_et=("11:00", "12:00"),
        chase_max_pct_from_ema20=0.005,
        min_bar_range_pct=0.0015,
        swing_lookback=5,
        stop_buffer=0.05,
        starting_equity=25000.0,
        risk_per_trade_pct=0.01,
        max_trades_per_day=3,
        cooldown_bars_after_stop=3,
        eod_flat_time_et="15:55",
        slippage_bps=5,
        commission_per_trade=0.0,
    )
    base.update(overrides)
    return Config(**base)


def _trending_up_bars(n=80):
    idx = pd.date_range("2024-06-03 09:30", periods=n, freq="5min", tz="America/New_York")
    # Flat then ramp to trigger cross
    base = np.concatenate([np.full(40, 10.0), np.linspace(10.0, 11.5, n - 40)])
    close = pd.Series(base, index=idx)
    df = pd.DataFrame(
        {
            "open": close - 0.02,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": pd.Series(np.full(n, 5000.0), index=idx),
        }
    )
    return df


def test_swing_low_stop():
    df = pd.DataFrame({"low": [10.0, 9.8, 9.5, 9.7, 10.1, 10.2]})
    stop = swing_low_stop(df, idx=5, lookback=5, buffer=0.05)
    assert abs(stop - (9.5 - 0.05)) < 1e-9


def test_no_trade_window_blocks_entries():
    cfg = _cfg()
    df = with_indicators(_trending_up_bars())
    sig = compute_signals(df, cfg)
    # Any entry signal between 11:00 and 12:00 ET must be False
    local = sig.index.tz_convert("America/New_York").time
    import datetime as dt
    mask = [(t >= dt.time(11, 0)) and (t < dt.time(12, 0)) for t in local]
    assert not sig.loc[mask, "entry_signal"].any()


def test_cross_up_detected():
    cfg = _cfg()
    df = with_indicators(_trending_up_bars())
    sig = compute_signals(df, cfg)
    assert sig["cross_up"].sum() >= 1


def test_entry_requires_close_above_emas():
    cfg = _cfg()
    df = with_indicators(_trending_up_bars())
    sig = compute_signals(df, cfg)
    entries = sig[sig["entry_signal"]]
    assert (entries["close"] > entries["ema_fast"]).all()
    assert (entries["close"] > entries["ema_slow"]).all()
