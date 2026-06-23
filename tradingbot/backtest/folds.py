"""Walk-forward fold evaluator.

Splits a bar series into N sequential equal-length slices, runs the strategy on
each slice, and aggregates per-fold OOS stats. This is the trader-grade
robustness test: a strategy that wins in 6+ of 8 independent forward windows on
multiple tickers is unlikely to be a fluke.

The strategy fn is called ONCE on the full series so indicator warmup spans
fold boundaries cleanly; we then slice the prepared df and run the engine on
each chunk independently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from ..config import Config
from .engine import run_backtest

StratFn = Callable[[pd.DataFrame, Config, dict], pd.DataFrame]


@dataclass
class FoldResult:
    fold_idx: int
    start: pd.Timestamp
    end: pd.Timestamp
    trades: int
    win_rate: float
    pf: float
    pnl: float


def evaluate(
    bars: pd.DataFrame,
    cfg: Config,
    strat_fn: StratFn,
    params: dict,
    n_folds: int = 8,
    min_trades_per_fold: int = 10,
) -> list[FoldResult]:
    df = strat_fn(bars, cfg, params)
    n = len(df)
    fold_len = n // n_folds
    out: list[FoldResult] = []
    for k in range(n_folds):
        lo = k * fold_len
        hi = (k + 1) * fold_len if k < n_folds - 1 else n
        slice_df = df.iloc[lo:hi]
        if len(slice_df) < 50:
            continue
        res = run_backtest(slice_df, cfg)
        s = res.summary()
        pf_val = s.get("profit_factor", 0.0)
        if pf_val == float("inf"):
            pf_val = 5.0  # clip lottery-fold infinity
        out.append(FoldResult(
            fold_idx=k,
            start=slice_df.index[0],
            end=slice_df.index[-1],
            trades=s.get("trades", 0),
            win_rate=s.get("win_rate", 0.0),
            pf=pf_val,
            pnl=s.get("total_pnl", 0.0),
        ))
    return out


def score_folds(
    folds: list[FoldResult],
    min_trades_per_fold: int = 10,
    min_valid_folds: int = 6,
    min_profitable_share: float = 0.60,
    pf_clip: float = 3.0,
) -> dict:
    """Trader-grade score.

    Returns dict with `score` (the number Optuna maximizes) and diagnostics.

    Rules:
      - A fold is "valid" if it has >= min_trades_per_fold trades.
      - Strategy is "real" only if it has >= min_valid_folds valid folds AND
        >= min_profitable_share of those folds are profitable (pf > 1.0).
      - Score for a real strategy = mean(min(pf, pf_clip)) over valid folds.
      - Otherwise score = 0.1 * (profitable_share) (low but signed, so Optuna
        gradient still nudges away from clearly broken regions).
    """
    valid = [f for f in folds if f.trades >= min_trades_per_fold]
    if not valid:
        return {"score": 0.0, "valid_folds": 0, "profitable_share": 0.0,
                "mean_pf": 0.0, "total_pnl": 0.0, "total_trades": 0}
    profitable = [f for f in valid if f.pf > 1.0]
    profitable_share = len(profitable) / len(valid)
    mean_pf_clipped = sum(min(f.pf, pf_clip) for f in valid) / len(valid)
    total_pnl = sum(f.pnl for f in folds)
    total_trades = sum(f.trades for f in folds)

    if len(valid) >= min_valid_folds and profitable_share >= min_profitable_share:
        score = mean_pf_clipped
    else:
        score = 0.1 * profitable_share

    return {
        "score": score,
        "valid_folds": len(valid),
        "profitable_folds": len(profitable),
        "profitable_share": profitable_share,
        "mean_pf": mean_pf_clipped,
        "total_pnl": total_pnl,
        "total_trades": total_trades,
    }


def evaluate_multi_ticker(
    bars_by_ticker: dict[str, pd.DataFrame],
    cfg: Config,
    strat_fn: StratFn,
    params: dict,
    n_folds: int = 8,
    min_trades_per_fold: int = 10,
    min_valid_folds: int = 6,
    min_profitable_share: float = 0.60,
    min_tickers_pass: int = 3,
    require_positive_pnl: bool = False,
) -> dict:
    """Run walk-forward across multiple tickers and aggregate.

    Final score = mean of per-ticker scores, but only counts a ticker as
    "passing" if it meets the per-ticker gate. Requires `min_tickers_pass`
    tickers to pass for a non-trivial score.
    """
    per_ticker: dict[str, dict] = {}
    fold_dump: dict[str, list[dict]] = {}
    for tk, bars in bars_by_ticker.items():
        from dataclasses import replace as _replace
        tk_cfg = _replace(cfg, ticker=tk)
        folds = evaluate(bars, tk_cfg, strat_fn, params, n_folds=n_folds,
                         min_trades_per_fold=min_trades_per_fold)
        sc = score_folds(folds, min_trades_per_fold=min_trades_per_fold,
                         min_valid_folds=min_valid_folds,
                         min_profitable_share=min_profitable_share)
        per_ticker[tk] = sc
        fold_dump[tk] = [
            {"fold": f.fold_idx, "start": str(f.start), "end": str(f.end),
             "trades": f.trades, "pf": f.pf, "pnl": f.pnl,
             "win_rate": f.win_rate}
            for f in folds
        ]

    passers = [tk for tk, sc in per_ticker.items() if sc["score"] >= 1.0]
    mean_score = sum(sc["score"] for sc in per_ticker.values()) / max(1, len(per_ticker))
    total_pnl = sum(sc["total_pnl"] for sc in per_ticker.values())
    total_trades = sum(sc["total_trades"] for sc in per_ticker.values())

    if len(passers) >= min_tickers_pass:
        final_score = mean_score
    else:
        final_score = 0.1 * (len(passers) / max(1, len(per_ticker)))

    # Floor losers: a strategy with non-positive aggregate training P&L should
    # not score above the trivial-passers floor regardless of its per-fold PF.
    if require_positive_pnl and total_pnl <= 0 and final_score > 0.1:
        final_score = 0.1 * (len(passers) / max(1, len(per_ticker)))

    return {
        "score": final_score,
        "mean_per_ticker_score": mean_score,
        "tickers_passed": passers,
        "n_tickers_passed": len(passers),
        "total_pnl": total_pnl,
        "total_trades": total_trades,
        "per_ticker": per_ticker,
        "folds": fold_dump,
    }
