"""Out-of-sample holdout grader.

Reads the top survivors from results/optuna_journal.log (trained on 2022-2024)
and re-evaluates them on a HOLDOUT window the optimizer has never seen
(2025-01-01 .. today). This is the honesty check: anything that collapses on
holdout is overfit and must be discarded — no retuning allowed, no peeking.

Usage:
    python -m scripts.holdout                 # default: top 20 realistic candidates
    python -m scripts.holdout --top 50
    python -m scripts.holdout --min-tickers-train 4   # gate before holdout

Output: ranked survival report comparing TRAIN vs HOLDOUT for each candidate.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tradingbot.backtest.folds import evaluate_multi_ticker
from tradingbot.config import Config
from tradingbot.data.loader import load_bars
from tradingbot.strategy.families import FAMILIES

# Holdout = data the optimizer never touched. KEEP IT THAT WAY.
HOLDOUT_START = "2025-01-01"
HOLDOUT_END = date.today().isoformat()

# Must mirror optimize.py
TICKERS = ["SPY", "QQQ", "DIA", "IWM", "SOXL", "TQQQ", "GLD", "TLT", "XLE"]
INTERVALS = ["15m", "1h", "1d"]
N_FOLDS = 4  # shorter holdout window => fewer folds
MIN_TRADES_PER_FOLD = {"15m": 6, "1h": 4, "1d": 2}
MIN_VALID_FOLDS = {"15m": 3, "1h": 2, "1d": 2}
MIN_PROFITABLE_SHARE = 0.55
STORAGE_PATH = "results/optuna_journal.log"
FAMILIES_LIST = [
    "ema_cross", "donchian", "bb_revert", "bb_breakout", "vwap_revert",
    "rsi2", "macd_cross", "keltner_breakout", "supertrend",
]


def collect_candidates(min_tickers_train: int, top: int, storage_path: str, study_suffix: str) -> list[dict]:
    storage = JournalStorage(JournalFileBackend(storage_path))
    rows: list[dict] = []
    for fam in FAMILIES_LIST:
        for iv in INTERVALS:
            try:
                study = optuna.load_study(study_name=f"{fam}_{iv}{study_suffix}", storage=storage)
            except KeyError:
                continue
            for t in study.trials:
                if t.state.name != "COMPLETE" or t.value is None:
                    continue
                ua = t.user_attrs or {}
                tp = ua.get("n_tickers_passed", 0)
                if tp < min_tickers_train:
                    continue
                rows.append({
                    "family": fam,
                    "interval": iv,
                    "trial": t.number,
                    "params": t.params,
                    "train_score": t.value,
                    "train_pnl": ua.get("total_pnl", 0.0),
                    "train_trades": ua.get("total_trades", 0),
                    "train_tickers_passed": tp,
                    "train_tickers": ua.get("tickers_passed", []),
                })
    rows.sort(key=lambda r: (r["train_tickers_passed"], r["train_score"], r["train_pnl"]), reverse=True)
    return rows[:top]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20, help="how many top candidates to retest")
    ap.add_argument("--min-tickers-train", type=int, default=4,
                    help="only test candidates that already passed N+ tickers in training")
    ap.add_argument("--export", type=str, default="results/holdout.json")
    ap.add_argument("--storage", type=str, default=STORAGE_PATH,
                    help="optuna journal file to grade (default: results/optuna_journal.log)")
    ap.add_argument("--study-suffix", type=str, default="",
                    help="optional study-name suffix used when running the optimizer with --suffix")
    args = ap.parse_args()

    print(f"\nHOLDOUT TEST   train: 2022-01-01..2024-12-31     holdout: {HOLDOUT_START}..{HOLDOUT_END}")
    print(f"tickers: {TICKERS}     intervals: {INTERVALS}\n")

    cands = collect_candidates(args.min_tickers_train, args.top, args.storage, args.study_suffix)
    if not cands:
        print(f"No candidates with >= {args.min_tickers_train} tickers passed in training. "
              "Let the optimizer run longer, or lower --min-tickers-train.")
        return 0
    print(f"Evaluating {len(cands)} candidates on holdout...\n")

    # Load holdout bars once per interval (single process, simpler).
    bars_by_interval: dict[str, dict] = {}
    needed_intervals = sorted({c["interval"] for c in cands})
    for iv in needed_intervals:
        bars_by_interval[iv] = {}
        for tk in TICKERS:
            print(f"  loading {tk} {iv}...", end=" ", flush=True)
            bars_by_interval[iv][tk] = load_bars(tk, HOLDOUT_START, HOLDOUT_END,
                                            interval=iv, source="alpaca")
            print(f"{len(bars_by_interval[iv][tk])} bars")
    print()

    cfg = replace(
        Config.from_yaml("config/default.yaml"),
        slippage_bps=5,
        dynamic_slippage=True,
        slippage_range_mult=0.10,
    )

    results = []
    for i, c in enumerate(cands, 1):
        fn = FAMILIES[c["family"]]["fn"]
        iv = c["interval"]
        try:
            res = evaluate_multi_ticker(
                bars_by_ticker=bars_by_interval[iv],
                cfg=cfg,
                strat_fn=fn,
                params=c["params"],
                n_folds=N_FOLDS,
                min_trades_per_fold=MIN_TRADES_PER_FOLD[iv],
                min_valid_folds=MIN_VALID_FOLDS[iv],
                min_profitable_share=MIN_PROFITABLE_SHARE,
                min_tickers_pass=1,  # don't pre-gate; report raw outcome
            )
        except Exception as e:
            print(f"  [{i:3d}] {c['family']:18s} {iv:>3s} t{c['trial']:<5d}  HOLDOUT FAIL: {e}")
            continue

        row = {
            **c,
            "holdout_score": res["score"],
            "holdout_pnl": res["total_pnl"],
            "holdout_trades": res["total_trades"],
            "holdout_tickers_passed": res["n_tickers_passed"],
            "holdout_tickers": res["tickers_passed"],
        }
        results.append(row)
        survived = "OK" if res["n_tickers_passed"] >= 2 and res["total_pnl"] > 0 else "X "
        n_tk = len(bars_by_interval[iv])
        print(f"  [{i:3d}] {survived} {c['family']:18s} {iv:>3s} t{c['trial']:<5d}  "
              f"train: pf={c['train_score']:.3f} pnl={c['train_pnl']:+7.0f} tk={c['train_tickers_passed']}/{n_tk}   |   "
              f"hold: pf={res['score']:.3f} pnl={res['total_pnl']:+7.0f} tk={res['n_tickers_passed']}/{n_tk} "
              f"({res['total_trades']} trades)")

    # Survivors = those that didn't collapse: profitable + at least 2 tickers passing.
    survivors = [r for r in results
                 if r["holdout_pnl"] > 0 and r["holdout_tickers_passed"] >= 2]
    survivors.sort(key=lambda r: (r["holdout_tickers_passed"], r["holdout_score"], r["holdout_pnl"]), reverse=True)

    print(f"\n{'='*100}")
    print(f" HOLDOUT SURVIVORS   {len(survivors)} / {len(results)} candidates lived")
    print(f"{'='*100}")
    if not survivors:
        print(" None. Every top candidate collapsed on out-of-sample data \u2014 the search has not")
        print(" found a generalizable edge yet. Let the optimizer run longer and re-grade later.")
    else:
        for r in survivors[:25]:
            n_tk = len(TICKERS)
            print(f"   {r['family']:18s} t{r['trial']:<5d}  "
                  f"train pf={r['train_score']:.3f} pnl={r['train_pnl']:+7.0f} ({r['train_tickers_passed']}/{n_tk})   "
                  f"hold pf={r['holdout_score']:.3f} pnl={r['holdout_pnl']:+7.0f} ({r['holdout_tickers_passed']}/{n_tk})")

    Path(args.export).parent.mkdir(parents=True, exist_ok=True)
    with open(args.export, "w") as f:
        json.dump({
            "holdout_window": [HOLDOUT_START, HOLDOUT_END],
            "tickers": TICKERS,
            "intervals": INTERVALS,
            "all": results,
            "survivors": survivors,
        }, f, indent=2, default=str)
    print(f"\nFull report: {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
