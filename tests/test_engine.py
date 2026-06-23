import numpy as np
import pandas as pd

from tradingbot.backtest.engine import run_backtest
from tradingbot.config import Config
from tradingbot.strategy.indicators import with_indicators
from tradingbot.strategy.rules import compute_signals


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


def _bars(n=80):
    idx = pd.date_range("2024-06-03 09:30", periods=n, freq="5min", tz="America/New_York")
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


def test_backtest_runs_and_returns_summary():
    cfg = _cfg()
    df = compute_signals(with_indicators(_bars()), cfg)
    res = run_backtest(df, cfg)
    summary = res.summary()
    assert "trades" in summary
