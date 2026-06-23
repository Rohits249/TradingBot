from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    ticker: str
    timeframe: str
    timezone: str
    ema_fast: int
    ema_slow: int
    vol_ma: int
    no_trade_window_et: tuple[str, str]
    chase_max_pct_from_ema20: float
    min_bar_range_pct: float
    swing_lookback: int
    stop_buffer: float
    starting_equity: float
    risk_per_trade_pct: float
    max_trades_per_day: int
    cooldown_bars_after_stop: int
    eod_flat_time_et: str
    slippage_bps: float
    commission_per_trade: float
    vol_filter: bool = True
    dynamic_slippage: bool = False
    slippage_range_mult: float = 0.10  # frac of bar-range pct added as slip when enabled

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(
            ticker=d["ticker"],
            timeframe=d["timeframe"],
            timezone=d["timezone"],
            ema_fast=d["indicators"]["ema_fast"],
            ema_slow=d["indicators"]["ema_slow"],
            vol_ma=d["indicators"]["vol_ma"],
            no_trade_window_et=tuple(d["filters"]["no_trade_window_et"]),  # type: ignore[arg-type]
            chase_max_pct_from_ema20=d["filters"]["chase_max_pct_from_ema20"],
            min_bar_range_pct=d["filters"]["min_bar_range_pct"],
            swing_lookback=d["entry"]["swing_lookback"],
            stop_buffer=d["entry"]["stop_buffer"],
            starting_equity=d["risk"]["starting_equity"],
            risk_per_trade_pct=d["risk"]["risk_per_trade_pct"],
            max_trades_per_day=d["risk"]["max_trades_per_day"],
            cooldown_bars_after_stop=d["risk"]["cooldown_bars_after_stop"],
            eod_flat_time_et=d["risk"]["eod_flat_time_et"],
            slippage_bps=d["costs"]["slippage_bps"],
            commission_per_trade=d["costs"]["commission_per_trade"],
            vol_filter=d.get("filters", {}).get("vol_filter", True),
            dynamic_slippage=d.get("costs", {}).get("dynamic_slippage", False),
            slippage_range_mult=d.get("costs", {}).get("slippage_range_mult", 0.10),
        )
