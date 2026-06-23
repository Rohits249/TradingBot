"""Optuna-driven self-running strategy optimizer.

Runs N parallel worker processes, each pulling trials from per-family Optuna
studies. Trials are scored via walk-forward across multiple tickers with a
trader-grade gate (see tradingbot.backtest.folds). Storage is a JournalFile
(safe for multi-process local runs); the study DB persists across restarts so
you can run overnight, kill, restart and resume.

Usage (run until you stop it):
    nohup .venv/bin/python -u -m scripts.optimize --workers 11 \
        > results/optimize.log 2>&1 &

Stop it cleanly any time:
    pkill -f scripts.optimize

Progress survives stop/restart/reboot — the JournalFile on disk is the source
of truth and every restart resumes from there (TPE samplers re-load history
via ``load_if_exists=True``).

Inspect progress while running (read-only, safe):
    .venv/bin/python -m scripts.leaderboard --top 20
"""
from __future__ import annotations

import argparse
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import optuna
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from tradingbot.backtest.folds import evaluate_multi_ticker
from tradingbot.config import Config
from tradingbot.data.loader import load_bars
from tradingbot.strategy.families import FAMILIES

# Silence optuna info logging in workers
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --- Settings -----------------------------------------------------------------
# TRAINING window only. The 2025+ data is held out for scripts/holdout.py and
# must NEVER be seen by the optimizer (no peeking, no re-tuning on it).
START = "2022-01-01"
END = "2024-12-31"
# Diversified universe: tech (SPY, QQQ, SOXL, TQQQ), small caps (IWM), gold
# (GLD), long bonds (TLT). Survives-on-N is a real cross-regime test, not just
# a tech-momentum check.
TICKERS = ["SPY", "QQQ", "DIA", "IWM", "SOXL", "TQQQ", "GLD", "TLT", "XLE"]
# Named ticker bundles selectable via --universe.
UNIVERSES = {
    "default": ["SPY", "QQQ", "DIA", "IWM", "SOXL", "TQQQ", "GLD", "TLT", "XLE"],
    "expanded": [
        # 9 original
        "SPY", "QQQ", "DIA", "IWM", "SOXL", "TQQQ", "GLD", "TLT", "XLE",
        # 7 added: sectors, factor, credit, EM
        "XLF", "XLK", "XLV", "XLY", "MTUM", "HYG", "EEM",
    ],
}
# Three timeframes searched in parallel.
INTERVALS = ["15m", "1h", "1d"]
N_FOLDS = 8
# Per-interval trade gates: fewer bars per fold => lower min-trade bar.
MIN_TRADES_PER_FOLD = {"15m": 8, "1h": 5, "1d": 3}
MIN_VALID_FOLDS = {"15m": 5, "1h": 4, "1d": 3}
MIN_PROFITABLE_SHARE = 0.65
# Default; recomputed at runtime to ~50% of the active universe.
MIN_TICKERS_PASS = 5
REQUIRE_POSITIVE_PNL = True
STORAGE_PATH = "results/optuna_journal.log"
STUDY_SUFFIX = ""

# Universal trend regime choices applied to every family entry.
TREND_CHOICES = ["none", "above_sma100", "above_sma200"]


def _suggest_trend(trial: optuna.Trial) -> str:
    return trial.suggest_categorical("trend_filter", TREND_CHOICES)


# --- Per-family Optuna suggestion functions ----------------------------------
def suggest_ema_cross(trial: optuna.Trial) -> dict:
    fast = trial.suggest_int("fast", 3, 21)
    slow = trial.suggest_int("slow", fast + 5, 80)
    return {
        "fast": fast,
        "slow": slow,
        "vwap_filter": trial.suggest_categorical("vwap_filter", [True, False]),
        "vol_filter": trial.suggest_categorical("vol_filter", [True, False]),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_donchian(trial: optuna.Trial) -> dict:
    return {
        "lookback": trial.suggest_int("lookback", 5, 100),
        "exit_lookback": trial.suggest_int("exit_lookback", 3, 50),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_bb_revert(trial: optuna.Trial) -> dict:
    return {
        "period": trial.suggest_int("period", 5, 50),
        "std_mult": trial.suggest_float("std_mult", 1.0, 3.5),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_bb_breakout(trial: optuna.Trial) -> dict:
    return {
        "period": trial.suggest_int("period", 5, 50),
        "std_mult": trial.suggest_float("std_mult", 1.0, 3.5),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_vwap_revert(trial: optuna.Trial) -> dict:
    return {
        "stretch_pct": trial.suggest_float("stretch_pct", 0.001, 0.025, log=True),
        "exit_mode": trial.suggest_categorical("exit_mode", ["above_vwap", "midline"]),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_rsi2(trial: optuna.Trial) -> dict:
    return {
        "rsi_period": trial.suggest_int("rsi_period", 2, 14),
        "oversold": trial.suggest_int("oversold", 3, 35),
        "overbought_exit": trial.suggest_int("overbought_exit", 45, 90),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_macd_cross(trial: optuna.Trial) -> dict:
    fast = trial.suggest_int("fast", 4, 20)
    slow = trial.suggest_int("slow", fast + 6, 50)
    return {
        "fast": fast,
        "slow": slow,
        "signal": trial.suggest_int("signal", 3, 15),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_keltner_breakout(trial: optuna.Trial) -> dict:
    return {
        "atr_mult": trial.suggest_float("atr_mult", 0.5, 4.0),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_supertrend(trial: optuna.Trial) -> dict:
    return {
        "atr_period": trial.suggest_int("atr_period", 5, 30),
        "mult": trial.suggest_float("mult", 1.0, 5.0),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_ibs_oversold(trial: optuna.Trial) -> dict:
    return {
        "ibs_threshold": trial.suggest_float("ibs_threshold", 0.05, 0.4),
        "trend_len": trial.suggest_categorical("trend_len", [50, 100, 150, 200]),
        "exit_sma": trial.suggest_int("exit_sma", 2, 15),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_nr7_breakout(trial: optuna.Trial) -> dict:
    return {
        "lookback": trial.suggest_int("lookback", 5, 20),
        "max_wait": trial.suggest_int("max_wait", 1, 4),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_gap_fade(trial: optuna.Trial) -> dict:
    return {
        "gap_pct": trial.suggest_float("gap_pct", 0.003, 0.03, log=True),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_connors_rsi2(trial: optuna.Trial) -> dict:
    return {
        "rsi_period": trial.suggest_int("rsi_period", 2, 4),
        "oversold": trial.suggest_int("oversold", 2, 20),
        "exit_sma": trial.suggest_int("exit_sma", 2, 15),
    }


def suggest_turn_of_month(trial: optuna.Trial) -> dict:
    return {
        "days_before": trial.suggest_int("days_before", 1, 5),
        "days_after": trial.suggest_int("days_after", 1, 5),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_overnight_drift(trial: optuna.Trial) -> dict:
    return {
        "lookback": trial.suggest_int("lookback", 3, 30),
        "trend_len": trial.suggest_categorical("trend_len", [50, 100, 150, 200]),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_elliott_wave_fib(trial: optuna.Trial) -> dict:
    fib_low = trial.suggest_float("fib_low", 0.236, 0.5)
    fib_high = trial.suggest_float("fib_high", max(0.5, fib_low + 0.05), 0.886)
    return {
        "zigzag_pct": trial.suggest_float("zigzag_pct", 0.02, 0.12, log=True),
        "fib_low": fib_low,
        "fib_high": fib_high,
        "trend_filter": _suggest_trend(trial),
    }


def suggest_long_horizon_momentum(trial: optuna.Trial) -> dict:
    return {
        "mom_lookback": trial.suggest_int("mom_lookback", 40, 252),
        "mom_threshold": trial.suggest_float("mom_threshold", -0.05, 0.20),
        "trend_len": trial.suggest_categorical("trend_len", [50, 100, 150, 200]),
        "trend_filter": _suggest_trend(trial),
    }


def suggest_vol_regime_dip(trial: optuna.Trial) -> dict:
    return {
        "rv_short": trial.suggest_categorical("rv_short", [10, 20, 30]),
        "rv_long": trial.suggest_categorical("rv_long", [60, 90, 120]),
        "vol_mult": trial.suggest_float("vol_mult", 1.0, 2.5),
        "high_lookback": trial.suggest_int("high_lookback", 10, 90),
        "drop_pct": trial.suggest_float("drop_pct", 0.02, 0.15, log=True),
        "trend_len": trial.suggest_categorical("trend_len", [100, 150, 200]),
        "exit_frac": trial.suggest_float("exit_frac", 0.95, 1.02),
        "trend_filter": _suggest_trend(trial),
    }


SUGGEST: dict[str, callable] = {
    "ema_cross": suggest_ema_cross,
    "donchian": suggest_donchian,
    "bb_revert": suggest_bb_revert,
    "bb_breakout": suggest_bb_breakout,
    "vwap_revert": suggest_vwap_revert,
    "rsi2": suggest_rsi2,
    "macd_cross": suggest_macd_cross,
    "keltner_breakout": suggest_keltner_breakout,
    "supertrend": suggest_supertrend,
    "ibs_oversold": suggest_ibs_oversold,
    "nr7_breakout": suggest_nr7_breakout,
    "gap_fade": suggest_gap_fade,
    "connors_rsi2": suggest_connors_rsi2,
    "turn_of_month": suggest_turn_of_month,
    "overnight_drift": suggest_overnight_drift,
    "elliott_wave_fib": suggest_elliott_wave_fib,
    "long_horizon_momentum": suggest_long_horizon_momentum,
    "vol_regime_dip": suggest_vol_regime_dip,
}


# --- Worker -------------------------------------------------------------------
def _build_objective(family: str, interval: str, bars_by_ticker: dict, cfg: Config):
    fn = FAMILIES[family]["fn"]
    suggester = SUGGEST[family]
    min_trades = MIN_TRADES_PER_FOLD[interval]
    min_valid = MIN_VALID_FOLDS[interval]

    def objective(trial: optuna.Trial) -> float:
        params = suggester(trial)
        res = evaluate_multi_ticker(
            bars_by_ticker=bars_by_ticker,
            cfg=cfg,
            strat_fn=fn,
            params=params,
            n_folds=N_FOLDS,
            min_trades_per_fold=min_trades,
            min_valid_folds=min_valid,
            min_profitable_share=MIN_PROFITABLE_SHARE,
            min_tickers_pass=MIN_TICKERS_PASS,
            require_positive_pnl=REQUIRE_POSITIVE_PNL,
        )
        trial.set_user_attr("total_pnl", res["total_pnl"])
        trial.set_user_attr("total_trades", res["total_trades"])
        trial.set_user_attr("n_tickers_passed", res["n_tickers_passed"])
        trial.set_user_attr("tickers_passed", res["tickers_passed"])
        trial.set_user_attr("mean_per_ticker_score", res["mean_per_ticker_score"])
        if res["total_trades"] == 0:
            return -1.0
        return res["score"]

    return objective


def _worker(worker_id: int, end_ts: float | None, families: list[str]) -> dict:
    # ignore SIGINT in worker so main can shut down cleanly; SIGTERM => clean exit
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _stop = {"flag": False}

    def _on_term(signum, frame):
        _stop["flag"] = True

    signal.signal(signal.SIGTERM, _on_term)

    # Lazy-load bars in each worker (each process has own memory). Load every
    # (ticker, interval) combo so workers can hop between intervals freely.
    cfg = replace(
        Config.from_yaml("config/default.yaml"),
        slippage_bps=5,
        dynamic_slippage=True,
        slippage_range_mult=0.10,
    )
    bars_by_interval = {
        iv: {tk: load_bars(tk, START, END, interval=iv, source="alpaca") for tk in TICKERS}
        for iv in INTERVALS
    }

    storage = JournalStorage(JournalFileBackend(STORAGE_PATH))
    # Targets: every (family, interval) pair becomes its own Optuna study —
    # but only if the family declares that interval as compatible.
    targets = [
        (fam, iv) for fam in families for iv in INTERVALS
        if iv in FAMILIES.get(fam, {}).get("intervals", INTERVALS)
    ]
    studies = {
        (fam, iv): optuna.create_study(
            study_name=f"{fam}_{iv}{STUDY_SUFFIX}",
            storage=storage,
            direction="maximize",
            sampler=TPESampler(seed=worker_id * 7919 + hash(iv) % 1000, n_startup_trials=20),
            load_if_exists=True,
        )
        for (fam, iv) in targets
    }
    objectives = {
        (fam, iv): _build_objective(fam, iv, bars_by_interval[iv], cfg)
        for (fam, iv) in targets
    }

    trials_done = 0
    idx = worker_id  # rotate start so workers don't all start on same target
    while not _stop["flag"] and (end_ts is None or time.time() < end_ts):
        fam, iv = targets[idx % len(targets)]
        idx += 1
        try:
            studies[(fam, iv)].optimize(objectives[(fam, iv)], n_trials=1,
                                  show_progress_bar=False, gc_after_trial=True)
            trials_done += 1
        except Exception as e:
            print(f"[w{worker_id}] {fam}_{iv} error: {e}")
    return {"worker": worker_id, "trials": trials_done}


# --- Main ---------------------------------------------------------------------
def main() -> None:
    global TICKERS, STORAGE_PATH, STUDY_SUFFIX, MIN_TICKERS_PASS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="Parallel worker processes (default: CPU count minus 1)")
    ap.add_argument("--hours", type=float, default=None,
                    help="Optional time budget in hours. If omitted, runs until you kill it (pkill -f scripts.optimize).")
    ap.add_argument("--family", default="all",
                    help="Comma-separated family names, or 'all'")
    ap.add_argument("--universe", default="default",
                    help="'default', 'expanded', or comma-separated tickers (e.g. SPY,QQQ,XLF)")
    ap.add_argument("--suffix", default="",
                    help="Optional study-name suffix. Use a fresh suffix to start cold studies.")
    ap.add_argument("--storage", default=None,
                    help="Override journal path. Default: results/optuna_journal.log (or _<suffix>.log if --suffix is set)")
    args = ap.parse_args()

    families = (
        list(SUGGEST.keys()) if args.family == "all"
        else [f.strip() for f in args.family.split(",") if f.strip() in SUGGEST]
    )
    if not families:
        raise SystemExit("No valid families selected")

    if args.universe in UNIVERSES:
        TICKERS = list(UNIVERSES[args.universe])
    else:
        TICKERS = [t.strip().upper() for t in args.universe.split(",") if t.strip()]
    STUDY_SUFFIX = f"_{args.suffix}" if args.suffix else ""
    STORAGE_PATH = args.storage or (
        f"results/optuna_journal_{args.suffix}.log" if args.suffix
        else "results/optuna_journal.log"
    )

    os.makedirs("results", exist_ok=True)
    print(f"Optimizing families: {families}")
    print(f"Intervals: {INTERVALS}  Tickers ({len(TICKERS)}): {TICKERS}")
    print(f"Window: {START} → {END}, Folds: {N_FOLDS}")
    print(f"Storage: {STORAGE_PATH}  Suffix: {STUDY_SUFFIX}")
    budget_str = f"{args.hours}h" if args.hours else "unlimited (stop with: pkill -f scripts.optimize)"
    print(f"Workers: {args.workers}, Budget: {budget_str}")

    # Pre-warm caches in main so all workers hit warm parquet.
    # Drop tickers whose data fetch fails (e.g. no Alpaca history) so workers
    # never block on a bad symbol.
    print("Pre-warming bar caches…")
    good: list[str] = []
    for tk in TICKERS:
        ok = True
        for iv in INTERVALS:
            try:
                df = load_bars(tk, START, END, interval=iv, source="alpaca")
                if df is None or len(df) < 50:
                    ok = False
                    print(f"  {tk} {iv}: empty/short ({0 if df is None else len(df)} bars) — dropping")
                    break
            except Exception as e:
                ok = False
                print(f"  {tk} {iv}: load failed ({e}) — dropping")
                break
        if ok:
            good.append(tk)
    TICKERS = good
    if len(TICKERS) < 3:
        raise SystemExit(f"Universe too small after pre-warm: {TICKERS}")
    MIN_TICKERS_PASS = max(3, int(round(0.5 * len(TICKERS))))
    print(f"  caches ready: {len(TICKERS)} tickers, min_tickers_pass={MIN_TICKERS_PASS}")

    end_ts = (time.time() + args.hours * 3600) if args.hours else None
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, wid, end_ts, families) for wid in range(args.workers)]
        try:
            for fut in as_completed(futs):
                res = fut.result()
                print(f"  worker {res['worker']} done: {res['trials']} trials")
        except KeyboardInterrupt:
            print("\nCtrl-C received — signalling workers to stop after current trial…")
            for pid in [p.pid for p in ex._processes.values()]:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for fut in futs:
                try:
                    fut.result(timeout=120)
                except Exception:
                    pass

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min.")
    print("Run leaderboard: .venv/bin/python -m scripts.leaderboard --top 20")


if __name__ == "__main__":
    main()
