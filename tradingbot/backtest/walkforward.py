"""Walk-forward optimization harness.

Splits historical bars into rolling (train, test) windows. For each window:
  1. Grid-search `param_grid` on the TRAIN slice — pick the params that maximize `metric`.
  2. Re-run with those locked params on the TEST slice.
  3. Collect the test-window trades into a single out-of-sample (OOS) result.

The OOS result is the honest estimate of live performance. If it's dramatically
worse than the in-sample (IS) winners, the edge is likely overfit noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product

import pandas as pd

from ..config import Config
from ..strategy.indicators import with_indicators
from ..strategy.rules import compute_signals
from .engine import BacktestResult, Trade, run_backtest


@dataclass
class WindowResult:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: dict
    is_metric: float
    oos_summary: dict
    oos_trades: list[Trade]


@dataclass
class WalkForwardResult:
    windows: list[WindowResult] = field(default_factory=list)
    all_oos_trades: list[Trade] = field(default_factory=list)

    def oos_summary(self) -> dict:
        if not self.all_oos_trades:
            return {"trades": 0}
        pnls = [t.pnl for t in self.all_oos_trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gross_win = sum(wins)
        gross_loss = -sum(losses)
        return {
            "windows": len(self.windows),
            "trades": len(self.all_oos_trades),
            "win_rate": len(wins) / len(self.all_oos_trades),
            "total_pnl": sum(pnls),
            "avg_win": (gross_win / len(wins)) if wins else 0.0,
            "avg_loss": (-gross_loss / len(losses)) if losses else 0.0,
            "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        }


def _score(result: BacktestResult, metric: str) -> float:
    s = result.summary()
    if s.get("trades", 0) == 0:
        return float("-inf")
    val = s.get(metric)
    if val is None:
        raise ValueError(f"Unknown metric '{metric}'. Valid: {list(s.keys())}")
    if val == float("inf"):
        # No losing trades — prefer over genuinely losing strategies but cap so
        # a single-trade winner doesn't dominate.
        return 1e9
    return float(val)


def _apply_params(cfg: Config, params: dict) -> Config:
    return replace(cfg, **params)


def _run_one(bars: pd.DataFrame, cfg: Config) -> BacktestResult:
    df = compute_signals(with_indicators(bars, cfg.ema_fast, cfg.ema_slow, cfg.vol_ma), cfg)
    return run_backtest(df, cfg)


def _grid(param_grid: dict) -> list[dict]:
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    return [dict(zip(keys, combo)) for combo in product(*(param_grid[k] for k in keys))]


def _slice_by_days(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return bars.loc[(bars.index >= start) & (bars.index < end)]


def walk_forward(
    bars: pd.DataFrame,
    cfg: Config,
    param_grid: dict,
    train_days: int = 60,
    test_days: int = 20,
    step_days: int | None = None,
    metric: str = "profit_factor",
) -> WalkForwardResult:
    """Rolling walk-forward.

    Parameters
    ----------
    bars : DataFrame with tz-aware DatetimeIndex (America/New_York), RTH only.
    cfg : Base Config — non-grid fields are kept fixed.
    param_grid : e.g. {"ema_fast": [7, 9, 11], "stop_buffer": [0.03, 0.05, 0.08]}.
                 Keys must be valid Config field names.
    train_days / test_days : calendar-day lengths of each window.
    step_days : how far to advance per window. Defaults to test_days (non-overlapping test).
    metric : key from BacktestResult.summary() to maximize on TRAIN.
    """
    if bars.empty:
        raise ValueError("bars is empty")
    step = step_days or test_days

    unique_days = pd.Index(bars.index.tz_convert("America/New_York").normalize().unique()).sort_values()
    if len(unique_days) < train_days + test_days:
        raise ValueError(
            f"Not enough trading days ({len(unique_days)}) for "
            f"train={train_days} + test={test_days}"
        )

    grid = _grid(param_grid)
    result = WalkForwardResult()

    i = 0
    while i + train_days + test_days <= len(unique_days):
        train_start = unique_days[i]
        train_end = unique_days[i + train_days]  # exclusive
        test_start = train_end
        test_end_idx = i + train_days + test_days
        test_end = unique_days[test_end_idx] if test_end_idx < len(unique_days) else (
            unique_days[-1] + pd.Timedelta(days=1)
        )

        train_bars = _slice_by_days(bars, train_start, train_end)
        test_bars = _slice_by_days(bars, test_start, test_end)
        if train_bars.empty or test_bars.empty:
            i += step
            continue

        best_score = float("-inf")
        # Fall back to the first combo if nothing trades on TRAIN — better than
        # silently locking in the bare base config.
        best_params: dict = grid[0] if grid else {}
        for params in grid:
            trial_cfg = _apply_params(cfg, params)
            trial_res = _run_one(train_bars, trial_cfg)
            score = _score(trial_res, metric)
            if score > best_score:
                best_score = score
                best_params = params

        locked_cfg = _apply_params(cfg, best_params)
        oos = _run_one(test_bars, locked_cfg)

        result.windows.append(
            WindowResult(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                best_params=best_params,
                is_metric=best_score,
                oos_summary=oos.summary(),
                oos_trades=oos.trades,
            )
        )
        result.all_oos_trades.extend(oos.trades)
        i += step

    return result


def simple_split(
    bars: pd.DataFrame,
    cfg: Config,
    param_grid: dict,
    train_frac: float = 0.7,
    metric: str = "profit_factor",
) -> WalkForwardResult:
    """One-shot train/test split — fastest sanity check before full walk-forward."""
    unique_days = pd.Index(bars.index.tz_convert("America/New_York").normalize().unique()).sort_values()
    split = int(len(unique_days) * train_frac)
    if split < 1 or split >= len(unique_days):
        raise ValueError("train_frac produces empty train or test set")
    train_days = split
    test_days = len(unique_days) - split
    return walk_forward(
        bars, cfg, param_grid,
        train_days=train_days, test_days=test_days,
        step_days=test_days, metric=metric,
    )
