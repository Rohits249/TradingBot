# PROJECT — Architecture & Design Notes

This document describes how the framework is put together: the data layer,
the indicator and signal library, the backtest engine that consumes them,
the walk-forward harness, the Optuna optimization loop with persistent
journal storage, the strict out-of-sample promotion gate, and the live
paper-trading runner scaffolding.

It is the *framework* doc. Specific strategies, tuned parameters, baskets,
and result artifacts are kept private.

---

## 1. Design goals

1. **One config object, one set of primitives, many strategies.** Every
   tunable lives in `tradingbot/config.py`'s `Config` dataclass. Every
   indicator (`ema`, `vwap`, `volume_sma`, …) lives in
   `tradingbot/strategy/indicators.py`. Strategy families are parameterized
   `fn(df, cfg, params) → df` callables registered in
   `tradingbot/strategy/families.py`. Adding a strategy never requires
   touching the engine.
2. **No look-ahead, ever.** Indicator computations only see past bars; the
   engine fills entries at *next* bar's open; walk-forward windows never
   peek into the test slice.
3. **Promote nothing without an OOS gate.** Even configurations that look
   spectacular in-sample are rejected if they fail the deflated-Sharpe test
   or the multi-criterion holdout filter.
4. **Parallel by default, resumable by design.** The Optuna loop uses a
   `JournalFileBackend` so any number of worker processes can share progress
   safely; killing and restarting always resumes from the on-disk journal.
5. **Cache aggressively.** Market data is downloaded once and stored as
   Parquet under `data_cache/`. After the first sweep, cache hit-rate is
   essentially 100%.

---

## 2. Architecture at a glance

```mermaid
flowchart TB
    subgraph data["Data Layer"]
        Y[yfinance daily adjusted]
        A[Alpaca intraday bars]
        C[(data_cache/*.parquet)]
        Y --> C
        A --> C
    end

    subgraph indicators["Indicators + Signals"]
        I1[tradingbot/strategy/indicators.py]
        I2[tradingbot/strategy/rules.py]
        I3[tradingbot/strategy/families.py]
    end

    subgraph engine["Backtest Engine"]
        E1[tradingbot/backtest/engine.py<br/>bar-by-bar execution]
        E2[tradingbot/backtest/walkforward.py<br/>rolling windows]
        E3[tradingbot/backtest/folds.py<br/>multi-ticker WF]
    end

    subgraph search["Search + Validation"]
        O[scripts/optimize.py<br/>Optuna + JournalStorage]
        P[scripts/promote.py<br/>deflated-Sharpe + holdout]
        L[scripts/leaderboard.py / status.py]
    end

    subgraph runner["Paper-trading Runner (scaffolding)"]
        R[tradingbot/broker/<br/>broker adapter interface]
        A2[Alpaca paper API]
    end

    C --> indicators
    indicators --> engine
    engine --> search
    search --> runner
    runner --> A2
```

---

## 3. The data layer

### 3.1 yfinance + parquet cache

`tradingbot/data/loader.py` uses a consistent caching pattern:

```python
def _adjusted_daily(ticker, start, end=None) -> pd.DataFrame:
    cache = CACHE_DIR / f"{ticker}_1d_adj_{start}_{end or 'now'}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = yf.download(ticker, start=start, end=end, interval="1d",
                     auto_adjust=True, progress=False, threads=False)
    ...
    df.to_parquet(cache)
    return df
```

- **`auto_adjust=True`** back-adjusts for splits and dividends in one pass —
  total-return math is correct without manually summing dividends.
- **Cache key includes start date** so different windows of the same ticker
  do not invalidate each other.
- **`threads=False`** because yfinance with `threads=True` deadlocks
  intermittently when called from multiple worker processes; keeping it
  serial inside `ProcessPoolExecutor` is safer.

### 3.2 Alpaca intraday bars

`tradingbot/data/alpaca_loader.py` loads minute-level bars from the Alpaca
historical data API for any backtest that needs intraday execution
semantics. Bars are cached alongside the daily Parquets with filename
pattern `{TICKER}_{INTERVAL}_{START}_{END}_alpaca.parquet`.

---

## 4. The indicator & signal library

`tradingbot/strategy/indicators.py` ships the primitives:

| Indicator | Notes |
|---|---|
| `ema(series, length)` | Wilder-style exponential moving average |
| `volume_sma(volume, length)` | Simple moving average of volume |
| `session_vwap(df)` | Daily-anchored, typical-price weighted VWAP |
| `with_indicators(df, cfg)` | Attaches all of the above to a bar frame |

`tradingbot/strategy/rules.py` packages reusable entry/exit/filter conditions
(crossover detection, no-trade-window guards, chase filters, swing-low stop
buffers).

`tradingbot/strategy/families.py` is a registry of *parameterized strategy
families*. Each entry is a function with the uniform signature

```python
def family(df_raw: pd.DataFrame, cfg: Config, params: dict) -> pd.DataFrame:
    ...  # returns df with entry_signal, exit_signal, cross_up, cross_dn
```

and a declared parameter grid. The search harness enumerates
`grid × tickers × intervals` and the engine consumes the result without ever
knowing which family it came from.

---

## 5. The backtest engine

`tradingbot/backtest/engine.py` runs the bar-by-bar simulation:

- **Entries fill at the *next* bar's open**, never the current bar's close
  (eliminates look-ahead at the bar-resolution level).
- **Stops fill intra-bar at the stop price**, not the bar's low — i.e. if
  the stop is inside the bar's range, the fill is the stop, otherwise the
  open.
- **EOD-flat at 15:55 ET** for intraday strategies — the engine refuses to
  hold positions overnight when configured for intraday cadence.
- **Slippage and commission** are charged at every fill; both are
  `Config`-driven.

The engine returns a trade ledger (`pd.DataFrame`) and an equity curve. All
downstream scoring (Sharpe, drawdown, CAGR, turnover, win rate) operates on
those two artifacts.

---

## 6. The walk-forward harness

`tradingbot/backtest/walkforward.py` walks a single ticker through rolling
`(train_window, test_window)` slices. `tradingbot/backtest/folds.py` extends
that across multiple tickers: it scores each fold per-ticker and aggregates
to a multi-ticker robustness metric (e.g. "profitable on ≥3 of 9 tickers").

Hard rules enforced by the harness:

- The test window is **scored once and never tuned on**.
- The optimizer **never sees the holdout window** at all — it's a separate
  date range, used only by `scripts/promote.py` for the final gate.
- Any fold with insufficient trade count is **explicitly excluded** from the
  aggregate, not silently extrapolated.

---

## 7. The Optuna optimizer

`scripts/optimize.py` is the search driver:

- **`ProcessPoolExecutor`** spins N worker processes (one per CPU). Each
  worker pulls trials from the shared Optuna study.
- **`JournalFileBackend`** is the storage. Why journal-file instead of
  SQLite? Local multi-process safety without the lock contention SQLite
  exhibits under heavy concurrent writes. The journal is a single
  append-only file on disk — perfect for an overnight optimizer that may be
  killed/restarted/rebooted any number of times.
- **`load_if_exists=True`** on every `create_study` call. Restarting picks
  up the TPE sampler's history exactly where it left off; no warm-up cost
  paid twice.
- **Per-family studies.** Each strategy family has its own study so TPE
  doesn't try to compare a momentum config against a mean-reversion config
  in the same posterior.

Typical usage:

```bash
nohup .venv/bin/python -u -m scripts.optimize --workers 11 \
    > results/optimize.log 2>&1 &
```

Stop cleanly:

```bash
pkill -f scripts.optimize
```

Inspect progress (read-only, safe alongside a running optimizer):

```bash
.venv/bin/python -m scripts.leaderboard --top 20
.venv/bin/python -m scripts.status
```

---

## 8. The promotion gate

`scripts/promote.py` is the OOS firewall. It reads the optimizer's journal,
takes the top-K trials by training score, **re-evaluates them on the
holdout window**, and promotes only those that clear *every* criterion:

| Criterion | Default |
|---|---|
| Holdout total return | ≥ 20% |
| Holdout Sharpe | ≥ 1.0 |
| Profitable tickers | ≥ 3 of 9 |
| Holdout trades | ≥ 30 |
| Deflated Sharpe Ratio test | passes (multiple-testing correction) |

If nothing passes, the script **says so**. That is the correct behavior —
no retuning the gate to let something through.

---

## 9. The paper-trading runner scaffolding

`tradingbot/broker/` defines a thin broker-adapter interface
(`submit_order`, `positions`, `cancel_all`, `account_equity`). The Alpaca
implementation talks to the paper-trading REST API via `alpaca-py`.

Production runners (strategy-specific, kept private) reuse a common
operational pattern:

- **`--dry-run` is always first.** Print the plan, submit nothing.
- **Drift filter.** Don't trade if `|Δnotional| < MAX_DRIFT_FRAC × equity`.
- **Min trade.** `MIN_TRADE_NOTIONAL = $5` (Alpaca rejects sub-$1 orders).
- **Sells before buys.** Sort plans by `delta_dollars` (negatives first) so
  cash is freed before buys try to spend it.
- **Append-only JSONL log.** Every decision goes to `results/{runner}.jsonl`
  with a UTC timestamp. The log is the source of truth for reconciliation.
- **Calendar-aware.** First-trading-day-of-month / next-open / next-close
  helpers use Alpaca's official calendar API, not a hand-rolled holiday
  table.
- **Idempotent re-runs.** A second invocation in the same window discovers
  the prior submissions and no-ops them rather than double-submitting.

`scripts/status.py` is the read-only counterpart — pulls positions, equity,
and the last N JSONL events to a single human-friendly snapshot.

---

## 10. Testing

`tests/` covers the framework primitives:

- `test_indicators.py` — EMA / VWAP / volume-SMA correctness on small
  synthetic frames with known expected outputs.
- `test_rules.py` — entry/exit/filter rule edge cases (boundary bars,
  empty inputs, NaN propagation).
- `test_engine.py` — execution semantics: next-bar open fills, intra-bar
  stop fills, EOD flat, commission/slippage charging.
- `test_walkforward.py` — window slicing, no-look-ahead invariants,
  multi-fold aggregation.

CI runs `pytest -q` on every push against Python 3.11 and 3.12 — see
`.github/workflows/ci.yml`.

---

## 11. What's deliberately not here

- **Tuned strategy parameters.** The promoted configs that drive any live
  account are kept private.
- **Basket constituents.** Specific (ticker, filter) baskets and weight
  vectors are private.
- **Result artifacts.** `results/` (CSV / JSON / JSONL) is gitignored.
- **Strategy-specific runner scripts.** The live PM/AM and monthly runners
  are private. This repo ships only the broker-adapter interface and the
  operational-pattern documentation above.

If you want to use this framework with your own signals, plug a new family
into `tradingbot/strategy/families.py`, run `scripts/optimize.py`, gate
with `scripts/promote.py`, and write a runner against the broker interface.
