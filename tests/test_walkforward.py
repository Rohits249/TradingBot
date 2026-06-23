import numpy as np
import pandas as pd

from tradingbot.backtest.walkforward import simple_split, walk_forward
from tradingbot.config import Config


def _cfg(**overrides) -> Config:
    base = dict(
        ticker="TEST", timeframe="5min", timezone="America/New_York",
        ema_fast=9, ema_slow=20, vol_ma=50,
        no_trade_window_et=("11:00", "12:00"),
        chase_max_pct_from_ema20=0.005, min_bar_range_pct=0.0015,
        swing_lookback=5, stop_buffer=0.05,
        starting_equity=25000.0, risk_per_trade_pct=0.01,
        max_trades_per_day=3, cooldown_bars_after_stop=3,
        eod_flat_time_et="15:55",
        slippage_bps=5, commission_per_trade=0.0,
    )
    base.update(overrides)
    return Config(**base)


def _multi_day_bars(days: int = 10, bars_per_day: int = 78):
    """Build `days` RTH sessions of 5-min bars (78 bars/session)."""
    frames = []
    base_price = 10.0
    for d in range(days):
        start = pd.Timestamp("2024-06-03", tz="America/New_York") + pd.Timedelta(days=d)
        # Skip weekends to be realistic-ish
        while start.weekday() >= 5:
            start += pd.Timedelta(days=1)
        idx = pd.date_range(
            start.replace(hour=9, minute=30),
            periods=bars_per_day,
            freq="5min",
            tz="America/New_York",
        )
        # Random walk with a mild uptrend so we sometimes get crosses
        rng = np.random.default_rng(d)
        steps = rng.normal(0.001, 0.02, size=bars_per_day).cumsum()
        close = pd.Series(base_price + steps, index=idx)
        base_price = float(close.iloc[-1])
        df = pd.DataFrame(
            {
                "open": close - 0.01,
                "high": close + 0.04,
                "low": close - 0.04,
                "close": close,
                "volume": pd.Series(np.full(bars_per_day, 5000.0), index=idx),
            }
        )
        frames.append(df)
    return pd.concat(frames)


def test_simple_split_runs():
    cfg = _cfg()
    bars = _multi_day_bars(days=10)
    res = simple_split(
        bars, cfg, param_grid={"ema_fast": [7, 9], "stop_buffer": [0.05, 0.08]},
        train_frac=0.6,
    )
    assert len(res.windows) == 1
    w = res.windows[0]
    assert "ema_fast" in w.best_params
    assert "stop_buffer" in w.best_params


def test_walk_forward_produces_multiple_windows():
    cfg = _cfg()
    bars = _multi_day_bars(days=12)
    res = walk_forward(
        bars, cfg, param_grid={"ema_fast": [7, 9]},
        train_days=4, test_days=2, step_days=2,
    )
    assert len(res.windows) >= 2
    # Windows must not overlap into the future: test_start == train_end
    for w in res.windows:
        assert w.test_start == w.train_end


def test_walk_forward_empty_grid_uses_defaults():
    cfg = _cfg()
    bars = _multi_day_bars(days=8)
    res = walk_forward(bars, cfg, param_grid={}, train_days=4, test_days=2)
    # Best params should be empty dict
    assert all(w.best_params == {} for w in res.windows)
