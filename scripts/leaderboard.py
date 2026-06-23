"""Read the persistent Optuna study and rank every trial across every strategy
family by walk-forward score. Use this to see what the overnight optimizer
found.

Usage:
    .venv/bin/python -m scripts.leaderboard --top 30
    .venv/bin/python -m scripts.leaderboard --family ema_cross --top 50
"""
from __future__ import annotations

import argparse
import json
import os

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Override with: STORAGE=path/to/journal.log python -m scripts.leaderboard
STORAGE_PATH = os.environ.get("STORAGE", "results/optuna_journal.log")


def _open_storage() -> JournalStorage:
    if not os.path.exists(STORAGE_PATH):
        raise SystemExit(f"No optimizer DB yet at {STORAGE_PATH}. Run scripts.optimize first.")
    return JournalStorage(JournalFileBackend(STORAGE_PATH))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--family", default=None,
                    help="Filter to one family (e.g. ema_cross)")
    ap.add_argument("--min-tickers-passed", type=int, default=3)
    ap.add_argument("--export", default=None, help="Optional path to write JSON dump")
    args = ap.parse_args()

    storage = _open_storage()
    studies = optuna.get_all_study_summaries(storage=storage)
    if not studies:
        raise SystemExit("Storage exists but has no studies yet.")

    rows: list[dict] = []
    counts: dict[str, int] = {}
    for s in studies:
        name = s.study_name
        if args.family and not name.startswith(args.family):
            continue
        study = optuna.load_study(study_name=name, storage=storage)
        counts[name] = len(study.trials)
        for t in study.trials:
            if t.state.name != "COMPLETE":
                continue
            attrs = t.user_attrs or {}
            rows.append({
                "study": name,
                "trial": t.number,
                "score": t.value if t.value is not None else 0.0,
                "tickers_passed": attrs.get("n_tickers_passed", 0),
                "total_pnl": attrs.get("total_pnl", 0.0),
                "total_trades": attrs.get("total_trades", 0),
                "mean_per_ticker_score": attrs.get("mean_per_ticker_score", 0.0),
                "passed_list": attrs.get("tickers_passed", []),
                "params": dict(t.params),
            })

    if not rows:
        print("No completed trials yet. Let the optimizer run a bit longer.")
        return

    rows.sort(key=lambda r: (r["score"], r["total_pnl"]), reverse=True)
    filtered = [r for r in rows if r["tickers_passed"] >= args.min_tickers_passed]

    print(f"\nStudies: {len(counts)}, total completed trials: {len(rows)}")
    for n, c in sorted(counts.items()):
        print(f"  {n}: {c} trials")

    print(f"\n=== Top {args.top} by walk-forward score "
          f"(min {args.min_tickers_passed} tickers passed) ===")
    print(f"  {'rank':>4s}  {'study':22s}  {'score':>6s}  {'tk_pass':>7s}  "
          f"{'trades':>7s}  {'tot_pnl':>9s}  {'passed':18s}  params")
    for i, r in enumerate(filtered[:args.top], 1):
        pl = ",".join(r["passed_list"]) if r["passed_list"] else "-"
        print(
            f"  {i:>4d}  {r['study']:22s}  {r['score']:6.2f}  "
            f"{r['tickers_passed']:>7d}  {r['total_trades']:>7d}  "
            f"${r['total_pnl']:>8.0f}  {pl:18s}  {r['params']}"
        )

    if args.export:
        with open(args.export, "w") as f:
            json.dump({"all": rows, "filtered_top": filtered[:args.top]},
                      f, indent=2, default=str)
        print(f"\nWrote {args.export}")


if __name__ == "__main__":
    main()
