"""One-shot status report: progress + best candidates with profits.

Usage:
    .venv/bin/python -m scripts.status
"""
from __future__ import annotations

import os
import subprocess
import time

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Override with: STORAGE=path/to/journal.log python -m scripts.status
STORAGE_PATH = os.environ.get("STORAGE", "results/optuna_journal.log")


def _proc_info() -> tuple[int, float | None]:
    """Return (worker_count, oldest_etime_seconds_or_None)."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "scripts.optimize"], text=True
        ).strip().splitlines()
    except subprocess.CalledProcessError:
        return 0, None
    if not out:
        return 0, None
    # query etime in seconds for the oldest one (the parent)
    try:
        etimes = subprocess.check_output(
            ["ps", "-o", "etimes=", "-p", ",".join(out)], text=True
        ).strip().splitlines()
        oldest = max(int(e) for e in etimes if e.strip())
    except Exception:
        oldest = None
    return len(out), oldest


def _fmt_duration(secs: float | None) -> str:
    if secs is None:
        return "?"
    h, rem = divmod(int(secs), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s"


def main() -> None:
    if not os.path.exists(STORAGE_PATH):
        raise SystemExit(f"No journal yet at {STORAGE_PATH}.")

    storage = JournalStorage(JournalFileBackend(STORAGE_PATH))
    studies = optuna.get_all_study_summaries(storage=storage)

    rows: list[dict] = []
    per_family_best: dict[str, dict] = {}
    counts: dict[str, int] = {}
    trial_ts: list[float] = []
    for s in studies:
        study = optuna.load_study(study_name=s.study_name, storage=storage)
        n_done = 0
        for t in study.trials:
            if t.state.name != "COMPLETE":
                continue
            n_done += 1
            if t.datetime_complete is not None:
                trial_ts.append(t.datetime_complete.timestamp())
            r = {
                "study": s.study_name,
                "score": t.value if t.value is not None else 0.0,
                "tickers_passed": (t.user_attrs or {}).get("n_tickers_passed", 0),
                "passed_list": (t.user_attrs or {}).get("tickers_passed", []),
                "total_pnl": (t.user_attrs or {}).get("total_pnl", 0.0),
                "total_trades": (t.user_attrs or {}).get("total_trades", 0),
                "params": dict(t.params),
            }
            rows.append(r)
            cur = per_family_best.get(s.study_name)
            # rank per-family by (score, pnl); skip no-trade trials so display is informative
            if r["total_trades"] == 0:
                continue
            if cur is None or (r["score"], r["total_pnl"]) > (cur["score"], cur["total_pnl"]):
                per_family_best[s.study_name] = r
        counts[s.study_name] = n_done

    n_workers, etime = _proc_info()
    total = len(rows)

    # throughput: trials in the last 5 minutes
    now = time.time()
    recent = sum(1 for ts in trial_ts if now - ts <= 300)
    rate_per_hr = (recent / 5.0) * 60 if recent else 0

    print("=" * 78)
    print(f" OPTIMIZER STATUS  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    print("=" * 78)
    running = n_workers > 0
    print(f"  Status         : {'RUNNING' if running else 'STOPPED'}")
    print(f"  Processes      : {n_workers}  (expect 12 = 1 parent + 11 workers)")
    print(f"  Uptime         : {_fmt_duration(etime)}")
    print(f"  Trials total   : {total}")
    print(f"  Throughput     : {recent} trials in last 5 min  (~{rate_per_hr:.0f}/hr)")
    print(f"  Journal size   : {os.path.getsize(STORAGE_PATH)/1024/1024:.1f} MB")

    print("\n  Per-family completed trials:")
    for n in sorted(counts):
        print(f"    {n:24s} {counts[n]:>5d}")

    # ---- best per family (regardless of pass gate) ----
    print("\n" + "-" * 78)
    print(" BEST PER FAMILY (highest walk-forward score; ties broken by PnL)")
    print("-" * 78)
    print(f"  {'family':24s} {'score':>6s} {'tk_pass':>7s} {'trades':>7s} {'tot_pnl':>10s}  passed_on")
    fam_sorted = sorted(per_family_best.values(),
                        key=lambda r: (r["score"], r["total_pnl"]), reverse=True)
    for r in fam_sorted:
        pl = ",".join(r["passed_list"]) if r["passed_list"] else "-"
        print(f"  {r['study']:24s} {r['score']:6.2f} {r['tickers_passed']:>7d} "
              f"{r['total_trades']:>7d} ${r['total_pnl']:>9,.0f}  {pl}")

    # ---- realistic top candidates (≥3 tickers passed) ----
    realistic = [r for r in rows if r["tickers_passed"] >= 4]
    realistic.sort(key=lambda r: (r["score"], r["total_pnl"]), reverse=True)
    print("\n" + "-" * 78)
    print(f" REALISTIC CANDIDATES  (>=4 tickers passed walk-forward gate)   {len(realistic)} found")
    print("-" * 78)
    if not realistic:
        print("  None yet. Optimizer is still searching. Keep it running.")
    else:
        print(f"  {'rank':>4s} {'family':22s} {'score':>6s} {'tk':>3s} {'trades':>7s} {'tot_pnl':>10s}  params")
        for i, r in enumerate(realistic[:10], 1):
            print(f"  {i:>4d} {r['study']:22s} {r['score']:6.2f} {r['tickers_passed']:>3d} "
                  f"{r['total_trades']:>7d} ${r['total_pnl']:>9,.0f}  {r['params']}")

    # ---- best by raw profit (semi-realistic: ≥2 tickers, ≥40 trades) ----
    profitable = [r for r in rows if r["tickers_passed"] >= 3 and r["total_trades"] >= 60 and r["total_pnl"] > 0]
    profitable.sort(key=lambda r: r["total_pnl"], reverse=True)
    print("\n" + "-" * 78)
    print(" TOP PROFITS  (>=3 tickers passed, >=60 trades, profitable only)")
    print("-" * 78)
    if not profitable:
        print("  None yet that meet the bar.")
    else:
        print(f"  {'rank':>4s} {'family':22s} {'tot_pnl':>10s} {'trades':>7s} {'score':>6s} {'tk':>3s}  params")
        for i, r in enumerate(profitable[:10], 1):
            print(f"  {i:>4d} {r['study']:22s} ${r['total_pnl']:>9,.0f} {r['total_trades']:>7d} "
                  f"{r['score']:6.2f} {r['tickers_passed']:>3d}  {r['params']}")

    print("\n" + "=" * 78)
    if not running:
        print("  Optimizer is NOT running. Restart with:")
        print("    nohup .venv/bin/python -u -m scripts.optimize --workers 11 \\")
        print("        >> results/optimize.log 2>&1 & disown")
    else:
        print("  Stop cleanly: pkill -f scripts.optimize")
    print("=" * 78)


if __name__ == "__main__":
    main()
