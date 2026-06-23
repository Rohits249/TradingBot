# Trading — a Python backtest & paper-trading framework

[![CI](https://github.com/rohits249/TradingBot/actions/workflows/ci.yml/badge.svg)](https://github.com/rohits249/TradingBot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: Source-Available](https://img.shields.io/badge/license-source--available%20%E2%80%94%20all%20rights%20reserved-red.svg)](LICENSE)

A Python framework for backtesting, walk-forward validating, and paper-trading systematic equity strategies. Built from scratch as an end-to-end pipeline: data ingestion → indicator library → backtest engine → walk-forward harness → Optuna optimization → out-of-sample promotion gate → live Alpaca paper-trading runner.

This repository is the **framework**. The strategies developed on top of it (signal logic, tuned parameters, baskets, and result artifacts) are kept private.

> **Disclaimer.** Research project. No part of this repository is investment advice or a solicitation to trade. Backtested results are hypothetical. Use at your own risk.

---

## What it does

- **Pluggable strategy families** — each strategy is a parameterized function (`fn(df, cfg, params) → df`) that the engine evaluates uniformly. New strategies plug in without touching the engine.
- **Bar-by-bar backtest engine** with realistic execution semantics: entries fill at next bar's open, stops fill intra-bar at the stop price, EOD-flat, slippage and commission modeled.
- **Walk-forward harness** — rolling train/test windows, multi-ticker evaluation, multi-fold aggregation. No look-ahead, no peeking.
- **Optuna self-tuning loop** — TPE sampler over a `JournalFileBackend` so multi-process workers share progress safely and resume cleanly across restarts.
- **Promotion gate** — deflated-Sharpe test + multi-criterion holdout filter. Trials that look great in-sample but collapse OOS are explicitly rejected and reported.
- **Live paper runner scaffolding** — Alpaca SDK integration, dry-run-first pattern, append-only JSONL audit log, calendar-aware scheduling, drift filter, min-trade guard.
- **CI** — `pytest` runs automatically on every push against Python 3.11 and 3.12.

---

## Repository layout

```
trading/
├── tradingbot/                # The framework package
│   ├── config.py              # Single Config dataclass — every tunable lives here
│   ├── data/
│   │   ├── loader.py          # yfinance daily/intraday loader with parquet cache
│   │   └── alpaca_loader.py   # Alpaca historical bars
│   ├── strategy/
│   │   ├── indicators.py      # EMA, VWAP, volume SMA primitives
│   │   ├── rules.py           # Entry/exit/filter condition library
│   │   ├── families.py        # Parameterized strategy families (signal registry)
│   │   └── strategies.py      # High-level signal-rule composition
│   ├── backtest/
│   │   ├── engine.py          # Bar-by-bar execution engine
│   │   ├── walkforward.py     # Single-ticker rolling window walker
│   │   ├── walkforward_cli.py
│   │   ├── folds.py           # Multi-ticker walk-forward evaluator
│   │   └── run.py             # CLI: run a backtest on a config
│   └── broker/                # Paper / live broker adapter interface
├── scripts/                   # Framework drivers (strategy-agnostic)
│   ├── optimize.py            # Optuna parallel optimizer with JournalStorage
│   ├── promote.py             # Deflated-Sharpe + multi-criterion OOS gate
│   ├── leaderboard.py         # Read-only Optuna study ranker
│   ├── holdout.py             # 2025+ holdout grader (no retuning)
│   └── status.py              # One-shot Alpaca account / progress snapshot
├── tests/                     # Unit tests for engine + indicators + walk-forward
├── config/                    # Example YAML configs (SOXL 9/20 EMA baseline)
├── .github/workflows/ci.yml   # pytest on push, Python 3.11 + 3.12
├── pyproject.toml             # Dependencies + ruff + pytest config
├── PROJECT.md                 # Architecture deep-dive
└── SPEC.md                    # Example strategy spec (9/20 EMA on SOXL)
```

---

## Tech stack

- **Python 3.12**, `pandas`, `NumPy`
- **Optuna** (TPE sampler + `JournalFileBackend`) for parallel hyperparameter search
- **`ProcessPoolExecutor`** for parallel walk-forward backtests
- **yfinance** + **alpaca-py** for data; **Parquet** for caching
- **pytest** for the test suite, **ruff** for linting
- **GitHub Actions** for CI

---

## Quick start

```bash
# 1. Set up environment
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest

# 2. Run the example backtest (9/20 EMA on SOXL)
python -m tradingbot.backtest.run --ticker SOXL --start 2023-01-01 --end 2024-12-31

# 3. Walk-forward harness
python -m tradingbot.backtest.walkforward_cli --help

# 4. Optuna parallel optimizer
python -m scripts.optimize --workers 4

# 5. Promotion gate (OOS test)
python -m scripts.promote --top-k 20

# 6. (Optional) Paper-trade against Alpaca — bring your own runner script
cp .env.example .env        # fill in your own paper-account keys
```

> `data_cache/` and `results/` are regenerated by the pipelines and are not committed. The first time you run a backtest it will download and cache the bars it needs.

---

## Walk-forward methodology

Every promoted configuration goes through the same out-of-sample gate:

1. **Train window** — optimize parameters on a rolling 3-year slice.
2. **Test window** — score on the immediately-following 1-year slice. **No look-ahead.** No re-tuning on the test window.
3. **Promotion gate** — a trial is promoted only if it clears *all* of:
   - Minimum holdout total return
   - Minimum holdout Sharpe
   - Profitable on *N of M* tickers (cross-regime robustness)
   - Minimum trade count (to avoid lucky single-trade picks)
   - **Deflated Sharpe Ratio** test (multiple-testing correction)
4. **Anything that fails is rejected and reported.** No silent retuning.

See [PROJECT.md](PROJECT.md) for the full architecture.

---

## What's **not** in this repository

- Specific tuned strategy parameters
- Specific basket constituents and per-name signal logic
- Backtest result artifacts (CSV / JSON / JSONL)
- Live paper-trading runner scripts wired to a specific strategy

These are kept private. The framework above is fully runnable on your own
signals and parameters.

---

## License

**Source-available. All rights reserved.** See [LICENSE](LICENSE).

This repository is published publicly so prospective employers and reviewers
can evaluate the author's work. **No license is granted** to use, copy, modify,
redistribute, or deploy this code, in whole or in part, without the copyright
holder's express prior written permission. Viewing for evaluation purposes is
welcome; everything else requires permission.
