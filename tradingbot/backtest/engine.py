"""Bar-by-bar backtest engine. Deliberately simple and explicit so the execution
semantics match the spec exactly (entries fill at next bar's open, stops fill
intra-bar at the stop price)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from math import floor

import pandas as pd

from ..config import Config
from ..strategy.rules import swing_low_stop


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    shares: int
    stop_price: float
    exit_reason: str  # "signal" | "stop" | "eod"

    @property
    def pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.shares


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series | None = None

    def summary(self) -> dict:
        if not self.trades:
            return {"trades": 0}
        pnls = [t.pnl for t in self.trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gross_win = sum(wins)
        gross_loss = -sum(losses)
        return {
            "trades": len(self.trades),
            "win_rate": len(wins) / len(self.trades),
            "total_pnl": sum(pnls),
            "avg_win": (gross_win / len(wins)) if wins else 0.0,
            "avg_loss": (-gross_loss / len(losses)) if losses else 0.0,
            "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        }


def _parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def run_backtest(df: pd.DataFrame, cfg: Config) -> BacktestResult:
    """df must already contain indicator and signal columns from
    `with_indicators` and `compute_signals`."""
    required = {"open", "high", "low", "close", "volume", "ema_fast", "ema_slow",
                "vwap", "vol_ma", "entry_signal", "exit_signal"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing columns: {missing}")

    equity = cfg.starting_equity
    base_slip = cfg.slippage_bps / 10_000.0
    eod = _parse_hhmm(cfg.eod_flat_time_et)

    def _slip_for(bar_open: float, bar_high: float, bar_low: float) -> float:
        if not cfg.dynamic_slippage or bar_open <= 0:
            return base_slip
        bar_range_pct = (bar_high - bar_low) / bar_open
        return base_slip + cfg.slippage_range_mult * bar_range_pct

    trades: list[Trade] = []
    equity_pts: list[tuple[pd.Timestamp, float]] = []

    in_pos = False
    entry_time = entry_price = stop_price = 0.0
    shares = 0
    pending_entry = False  # entry signaled, fill at next open

    trades_today = 0
    cooldown_until_idx = -1
    last_day = None

    rows = df.reset_index().rename(columns={"index": "ts"})
    if "ts" not in rows.columns:
        rows = df.reset_index()
        rows = rows.rename(columns={rows.columns[0]: "ts"})

    n = len(rows)
    for i in range(n):
        ts: pd.Timestamp = rows.loc[i, "ts"]
        local = ts.tz_convert("America/New_York")
        day = local.normalize()
        if day != last_day:
            trades_today = 0
            last_day = day

        bar_open = float(rows.loc[i, "open"])
        bar_high = float(rows.loc[i, "high"])
        bar_low = float(rows.loc[i, "low"])

        # 1) Fill pending entry at this bar's open
        if pending_entry and not in_pos:
            slip = _slip_for(bar_open, bar_high, bar_low)
            fill = bar_open * (1 + slip)
            stop = swing_low_stop(df, i - 1, cfg.swing_lookback, cfg.stop_buffer)
            risk_per_share = fill - stop
            if risk_per_share > 0:
                size = floor(equity * cfg.risk_per_trade_pct / risk_per_share)
                if size >= 1:
                    in_pos = True
                    entry_time = ts
                    entry_price = fill
                    stop_price = stop
                    shares = size
                    trades_today += 1
            pending_entry = False

        # 2) If in position, check stop (intra-bar) then exit signals
        if in_pos:
            # Stop check first — assume worst case if bar gaps below
            if bar_low <= stop_price:
                slip = _slip_for(bar_open, bar_high, bar_low)
                fill = min(stop_price, bar_open) * (1 - slip)
                trades.append(Trade(entry_time, entry_price, ts, fill, shares,
                                    stop_price, "stop"))
                equity += (fill - entry_price) * shares
                in_pos = False
                cooldown_until_idx = i + cfg.cooldown_bars_after_stop
                shares = 0

        # 3) EOD flat — if still in position at/after EOD, exit at this bar's open
        if in_pos and local.time() >= eod:
            slip = _slip_for(bar_open, bar_high, bar_low)
            fill = bar_open * (1 - slip)
            trades.append(Trade(entry_time, entry_price, ts, fill, shares,
                                stop_price, "eod"))
            equity += (fill - entry_price) * shares
            in_pos = False
            shares = 0

        # 4) Exit signal fired at PREVIOUS bar close -> fill at THIS bar's open
        # We detect by checking previous row's exit_signal flag.
        if in_pos and i > 0 and bool(rows.loc[i - 1, "exit_signal"]):
            slip = _slip_for(bar_open, bar_high, bar_low)
            fill = bar_open * (1 - slip)
            trades.append(Trade(entry_time, entry_price, ts, fill, shares,
                                stop_price, "signal"))
            equity += (fill - entry_price) * shares
            in_pos = False
            shares = 0

        # 5) Set up entry for next bar if signal fires here and we're flat
        if (
            not in_pos
            and not pending_entry
            and bool(rows.loc[i, "entry_signal"])
            and trades_today < cfg.max_trades_per_day
            and i >= cooldown_until_idx
            and local.time() < eod
        ):
            pending_entry = True

        mark = bar_open if not in_pos else (entry_price + (bar_open - entry_price))
        equity_pts.append((ts, equity + (mark - entry_price) * shares if in_pos else equity))

    result = BacktestResult(trades=trades)
    if equity_pts:
        result.equity_curve = pd.Series(
            [v for _, v in equity_pts], index=[t for t, _ in equity_pts], name="equity"
        )
    return result
