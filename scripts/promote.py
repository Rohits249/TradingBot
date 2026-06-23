"""Strict OOS promotion gate.

Reads the Optuna journal (which contains in-sample / train-window trial
results), then takes the top-K trials by train score from each (family,
interval) study and re-evaluates them on the **holdout** window that the
optimizer has never seen.

A trial is promoted only if it clears ALL of:
  * Holdout total return  >= MIN_HOLDOUT_RETURN_PCT   (default 20%)
  * Holdout Sharpe        >= MIN_HOLDOUT_SHARPE       (default 1.0)
  * Profitable on         >= MIN_TICKERS_PROFITABLE   (default 3 of 9)
  * Total holdout trades  >= MIN_HOLDOUT_TRADES       (default 30)
  * Deflated Sharpe Ratio test passes (multiple-testing correction)

If nothing passes, the script SAYS SO. That is the correct behavior —
don't promote configurations that only looked good in-sample.

Usage:
    .venv/bin/python -m scripts.promote --top-k 20
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import replace
from datetime import datetime

import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from tradingbot.backtest.engine import run_backtest
from tradingbot.config import Config
from tradingbot.data.loader import load_bars
from tradingbot.strategy.families import FAMILIES

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Must match optimize.py
STORAGE_PATH = os.environ.get("STORAGE", "results/optuna_journal.log")
STUDY_SUFFIX = os.environ.get("SUFFIX", "")
HOLDOUT_START = os.environ.get("HOLDOUT_START", "2025-01-01")
HOLDOUT_END = os.environ.get("HOLDOUT_END", "2026-05-29")
_default_universe = "SPY,QQQ,DIA,IWM,SOXL,TQQQ,GLD,TLT,XLE"
TICKERS = [t.strip().upper() for t in os.environ.get("TICKERS", _default_universe).split(",") if t.strip()]

# Promotion gate thresholds — HARD bars
MIN_HOLDOUT_RETURN_PCT = 20.0       # total holdout PnL pct on per-ticker basis
MIN_HOLDOUT_SHARPE = 1.0
MIN_TICKERS_PROFITABLE = 3
MIN_HOLDOUT_TRADES = 30
DSR_THRESHOLD = 0.95                # deflated Sharpe ratio confidence


def _open_storage() -> JournalStorage:
    if not os.path.exists(STORAGE_PATH):
        raise SystemExit(f"No optimizer journal at {STORAGE_PATH}. Run scripts.optimize first.")
    return JournalStorage(JournalFileBackend(STORAGE_PATH))


def _ann_factor(interval: str) -> float:
    """Annualization factor for Sharpe based on bar frequency."""
    return {"1d": 252.0, "1h": 252.0 * 6.5, "15m": 252.0 * 26, "5m": 252.0 * 78}.get(interval, 252.0)


def _sharpe(returns: np.ndarray, ann: float) -> float:
    if len(returns) < 2:
        return 0.0
    std = returns.std(ddof=1)
    if std == 0 or not np.isfinite(std):
        return 0.0
    return float(returns.mean() / std * math.sqrt(ann))


def _deflated_sharpe(observed_sr: float, n_trials: int, n_returns: int,
                     skew: float = 0.0, kurt: float = 3.0) -> float:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio probability.

    Returns probability that observed SR is non-spuriously > 0 given
    `n_trials` independent strategies were searched. Use threshold 0.95.
    """
    if n_returns < 2 or n_trials < 1:
        return 0.0
    # Expected max Sharpe under null from n_trials draws (Bailey-LdP eqn 5)
    emc = 0.5772156649  # Euler-Mascheroni

    def z(p: float) -> float:
        return math.sqrt(2) * _erfinv(2 * p - 1)

    exp_max_sr = (1 - emc) * z(1 - 1.0 / n_trials) + emc * z(1 - 1.0 / (n_trials * math.e))
    # SR-hat variance correction
    num = (observed_sr - exp_max_sr) * math.sqrt(n_returns - 1)
    denom = math.sqrt(1 - skew * observed_sr + (kurt - 1) / 4 * observed_sr ** 2)
    if denom <= 0:
        return 0.0
    z_score = num / denom
    return 0.5 * (1 + math.erf(z_score / math.sqrt(2)))


def _erfinv(x: float) -> float:
    """Inverse error function approximation."""
    a = 0.147
    sign = 1 if x >= 0 else -1
    ln = math.log(1 - x * x) if abs(x) < 1 else -1e9
    t = 2 / (math.pi * a) + ln / 2
    return sign * math.sqrt(math.sqrt(t * t - ln / a) - t)


def _evaluate_holdout(family: str, interval: str, params: dict,
                      bars_by_ticker: dict, cfg: Config) -> dict:
    """Run a single param set on holdout across all tickers; return aggregated metrics."""
    fn = FAMILIES[family]["fn"]
    per_ticker = {}
    all_returns = []
    profitable = 0
    total_trades = 0
    total_pnl_pct = 0.0
    starting = cfg.starting_equity

    for tk, df in bars_by_ticker.items():
        if df is None or len(df) < 50:
            continue
        try:
            sig = fn(df, cfg, params)
        except Exception as e:
            per_ticker[tk] = {"error": str(e)}
            continue
        try:
            res = run_backtest(sig, cfg)
        except Exception as e:
            per_ticker[tk] = {"error": str(e)}
            continue
        final_eq = float(res.equity_curve.iloc[-1]) if res.equity_curve is not None and len(res.equity_curve) else starting
        pnl = final_eq - starting
        pct = pnl / starting * 100.0
        ntr = len(res.trades)
        per_ticker[tk] = {"pnl_pct": pct, "trades": ntr, "final_eq": final_eq}
        total_pnl_pct += pct
        total_trades += ntr
        if pct > 0:
            profitable += 1
        # daily returns from equity curve for Sharpe
        if res.equity_curve is not None and len(res.equity_curve) > 1:
            eq = res.equity_curve.to_numpy()
            rets = np.diff(eq) / eq[:-1]
            rets = rets[np.isfinite(rets)]
            if len(rets):
                all_returns.append(rets)

    if all_returns:
        cat = np.concatenate(all_returns)
        sharpe = _sharpe(cat, _ann_factor(interval))
    else:
        sharpe = 0.0

    avg_return_pct = total_pnl_pct / max(1, len(per_ticker))
    return {
        "avg_return_pct": avg_return_pct,
        "total_pnl_pct": total_pnl_pct,
        "n_tickers_profitable": profitable,
        "total_trades": total_trades,
        "sharpe": sharpe,
        "per_ticker": per_ticker,
        "n_returns": len(np.concatenate(all_returns)) if all_returns else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=10,
                    help="Top-K trials per (family,interval) study to re-evaluate on holdout")
    ap.add_argument("--family", default=None, help="Restrict to one family")
    ap.add_argument("--output", default="results/promotion_report.json")
    ap.add_argument("--min-train-tickers-passed", type=int, default=3)
    args = ap.parse_args()

    print(f"Promotion gate — holdout window {HOLDOUT_START} -> {HOLDOUT_END}")
    print(f"Hard bars: return>={MIN_HOLDOUT_RETURN_PCT}% sharpe>={MIN_HOLDOUT_SHARPE} "
          f"profitable_tickers>={MIN_TICKERS_PROFITABLE} trades>={MIN_HOLDOUT_TRADES} "
          f"DSR>={DSR_THRESHOLD}\n")

    storage = _open_storage()
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        raise SystemExit("Storage has no studies. Run scripts.optimize first.")

    cfg = replace(Config.from_yaml("config/default.yaml"), slippage_bps=5,
                  dynamic_slippage=True, slippage_range_mult=0.10)

    # Build bars cache per (interval) — reused across families with same interval
    bars_cache: dict[str, dict] = {}

    candidates = []   # (study_name, trial_number, params, train_score, interval, family)
    total_trials_searched = 0

    for s in summaries:
        name = s.study_name
        # Parse "family_interval_suffix" — interval is the second-last token if suffix
        # Our format: f"{fam}_{iv}{STUDY_SUFFIX}"
        parts = name.split("_")
        # Strip known suffix
        if parts[-1] == STUDY_SUFFIX:
            parts = parts[:-1]
        interval = parts[-1]
        family = "_".join(parts[:-1])
        if args.family and family != args.family:
            continue
        if family not in FAMILIES:
            continue

        study = optuna.load_study(study_name=name, storage=storage)
        trials = [t for t in study.trials if t.state.name == "COMPLETE"]
        total_trials_searched += len(trials)
        # Filter: must have passed min ticker count in training
        trials = [t for t in trials
                  if (t.user_attrs or {}).get("n_tickers_passed", 0) >= args.min_train_tickers_passed]
        # Top-K by train score
        trials.sort(key=lambda t: t.value or -1.0, reverse=True)
        for t in trials[:args.top_k]:
            candidates.append((name, t.number, dict(t.params), t.value, interval, family))

    if not candidates:
        print("No candidates met the minimum train-side filter. Nothing to evaluate.")
        return

    print(f"Searched {total_trials_searched} total trials across {len(summaries)} studies.")
    print(f"Re-evaluating {len(candidates)} top candidates on the holdout window...\n")

    results = []
    for i, (study_name, trial_n, params, train_score, interval, family) in enumerate(candidates, 1):
        if interval not in bars_cache:
            print(f"  Loading {interval} bars for holdout...")
            bars_cache[interval] = {}
            for tk in TICKERS:
                try:
                    bars_cache[interval][tk] = load_bars(
                        tk, HOLDOUT_START, HOLDOUT_END, interval=interval, source="alpaca")
                except Exception as e:
                    print(f"    skip {tk}/{interval}: {e}")

        h = _evaluate_holdout(family, interval, params, bars_cache[interval], cfg)
        dsr = _deflated_sharpe(h["sharpe"], n_trials=max(1, total_trials_searched),
                               n_returns=h["n_returns"])
        passes = (
            h["avg_return_pct"] >= MIN_HOLDOUT_RETURN_PCT
            and h["sharpe"] >= MIN_HOLDOUT_SHARPE
            and h["n_tickers_profitable"] >= MIN_TICKERS_PROFITABLE
            and h["total_trades"] >= MIN_HOLDOUT_TRADES
            and dsr >= DSR_THRESHOLD
        )
        row = {
            "study": study_name, "trial": trial_n, "family": family, "interval": interval,
            "train_score": train_score,
            "holdout_avg_return_pct": h["avg_return_pct"],
            "holdout_sharpe": h["sharpe"],
            "holdout_profitable_tickers": h["n_tickers_profitable"],
            "holdout_total_trades": h["total_trades"],
            "deflated_sharpe_prob": dsr,
            "passes_gate": passes,
            "params": params,
            "per_ticker": h["per_ticker"],
        }
        results.append(row)
        flag = "PASS" if passes else "fail"
        print(f"  [{i:3d}/{len(candidates)}] {family:18s} {interval:3s} t#{trial_n:4d}  "
              f"ret={h['avg_return_pct']:6.1f}%  sh={h['sharpe']:5.2f}  "
              f"prof={h['n_tickers_profitable']}/{len(bars_cache[interval])}  "
              f"trd={h['total_trades']:4d}  dsr={dsr:.2f}  {flag}")

    survivors = [r for r in results if r["passes_gate"]]
    survivors.sort(key=lambda r: r["holdout_avg_return_pct"], reverse=True)

    os.makedirs("results", exist_ok=True)
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "holdout_window": [HOLDOUT_START, HOLDOUT_END],
        "thresholds": {
            "min_holdout_return_pct": MIN_HOLDOUT_RETURN_PCT,
            "min_holdout_sharpe": MIN_HOLDOUT_SHARPE,
            "min_tickers_profitable": MIN_TICKERS_PROFITABLE,
            "min_holdout_trades": MIN_HOLDOUT_TRADES,
            "dsr_threshold": DSR_THRESHOLD,
        },
        "n_candidates_evaluated": len(results),
        "n_survivors": len(survivors),
        "survivors": survivors,
        "all_results": results,
    }
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print("\n" + "=" * 76)
    if not survivors:
        print("  NO STRATEGY MEETS THE PROMOTION GATE.")
        print("  This is the correct outcome when the data says nothing works.")
        print("  Do NOT deploy in-sample winners. Wait for the optimizer to find more,")
        print("  add more strategy families, or accept that the bar may be too high.")
    else:
        print(f"  {len(survivors)} STRATEG{'Y' if len(survivors)==1 else 'IES'} PASSED THE GATE:")
        for r in survivors[:10]:
            print(f"    - {r['family']:18s} {r['interval']:3s}  "
                  f"ret={r['holdout_avg_return_pct']:6.1f}%  sh={r['holdout_sharpe']:.2f}  "
                  f"dsr={r['deflated_sharpe_prob']:.2f}")
    print("=" * 76)
    print(f"\nFull report: {args.output}")


if __name__ == "__main__":
    main()
