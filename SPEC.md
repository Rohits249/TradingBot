# Strategy Spec: 5-Minute Momentum Crossover

This is the authoritative spec. Code must match this document; if they diverge, fix one of them and note the change here.

## 1. Parameters

| Name | Default | Notes |
|---|---|---|
| `TICKER` | `SOXL` | |
| `TIMEFRAME` | `5min` | Regular trading hours bars only |
| `EMA_FAST` | `9` | |
| `EMA_SLOW` | `20` | |
| `VOL_MA` | `50` | SMA of volume |
| `CHASE_MAX_PCT_FROM_EMA20` | `0.005` | Reject entries if `Close > EMA_20 * (1 + this)` |
| `MIN_BAR_RANGE_PCT` | `0.0015` | Trigger candle must have `(High-Low)/Close > this` (replaces broken chop filter) |
| `SWING_LOOKBACK` | `5` | Bars (inclusive of trigger) for swing-low calc |
| `STOP_BUFFER` | `0.05` | Dollars below swing low |
| `RISK_PER_TRADE_PCT` | `0.01` | 1% of equity at risk per trade |
| `MAX_TRADES_PER_DAY` | `3` | |
| `COOLDOWN_BARS_AFTER_STOP` | `3` | Skip entries for N bars after a stop-out |
| `EOD_FLAT_TIME_ET` | `15:55` | Force-close before market close |
| `SLIPPAGE_BPS` | `5` | 5 basis points per side (~$0.01 per $20) |
| `COMMISSION_PER_TRADE` | `0.00` | Schwab is $0 equity commissions |
| `TIMEZONE` | `America/New_York` | DST-aware |
| `NO_TRADE_WINDOW_ET` | `11:00–12:00` | Closing-time of bar must NOT fall in here |

## 2. Indicators

All computed on regular-trading-hours 5-min bars (9:30–16:00 ET).

- `EMA_9`, `EMA_20` — EMA of Close, standard recursion `EMA_t = α·Close + (1-α)·EMA_{t-1}`, α = 2/(N+1).
- `VWAP` — session-anchored, reset each trading day at 9:30 ET. Computed from RTH bars using typical price `(H+L+C)/3` weighted by volume.
- `VOL_50` — SMA of volume over last 50 bars.

## 3. Pre-trade filters

All must be true at trigger-bar close:

1. **Time filter** — bar close timestamp is NOT in `NO_TRADE_WINDOW_ET`.
2. **Trend filter** — `Close > VWAP`.
3. **Range filter** — `(High - Low) / Close > MIN_BAR_RANGE_PCT` (replaces the original chop filter, which mathematically conflicted with the cross condition).
4. **Chase filter** — `Close <= EMA_20 * (1 + CHASE_MAX_PCT_FROM_EMA20)`. This is the corrected version; the original Gemini formulation never rejected anything because the EMA gap is ~0 on the cross bar.
5. **Daily caps** — trades-today < `MAX_TRADES_PER_DAY`, and no entries during cooldown after a stop.

## 4. Long entry

A long entry fires at the close of bar `t` when:

1. **Cross:** `EMA_9[t-1] <= EMA_20[t-1]` AND `EMA_9[t] > EMA_20[t]`.
2. **Close confirm:** `Close[t] > EMA_9[t]` AND `Close[t] > EMA_20[t]`.
3. **Volume:** `Volume[t] > VOL_50[t]` OR `Volume[t-1] > VOL_50[t-1]`.
4. **All pre-trade filters** pass.

**Execution:** market buy at `Open[t+1]` plus slippage.

## 5. Position sizing

```
risk_per_share = entry_price - stop_price
shares = floor(equity * RISK_PER_TRADE_PCT / risk_per_share)
```

If `risk_per_share <= 0` or `shares < 1`, skip the trade.

## 6. Stop-loss

- **Calculation (at entry):** `stop = min(Low[t-SWING_LOOKBACK+1 .. t]) - STOP_BUFFER`.
- **Execution (intra-bar):** if any subsequent bar's `Low <= stop`, fill at `stop - slippage`. In backtest, assume fill at `stop` if the bar gaps below; otherwise fill exactly at `stop`.

## 7. Exit (trailing)

If stop hasn't triggered, exit at close of bar `t` when:

1. `EMA_9[t-1] >= EMA_20[t-1]` AND `EMA_9[t] < EMA_20[t]` (cross down).
2. `Close[t] < EMA_9[t]` AND `Close[t] < EMA_20[t]`.

**Execution:** market sell at `Open[t+1]` minus slippage.

## 8. End-of-day flat

If a position is still open at `EOD_FLAT_TIME_ET`, market sell at the next bar's open. No overnight holds — 3x ETFs are too dangerous to carry.

## 9. Slippage & fee model

- Slippage: `price * SLIPPAGE_BPS / 10_000` applied against you on entries and exits.
- Commission: `COMMISSION_PER_TRADE` per side.

## 10. Known issues / decisions

- **Original "chop filter" dropped.** It mathematically can't fire on the cross bar because the EMA gap crosses through zero. Replaced with a bar-range filter that captures the same intent (avoid trading dead bars).
- **Original "chase filter" replaced.** EMA-spread version was always trivially true at the cross. Replaced with distance-from-EMA_20 on the close price.
- **VWAP** uses typical price, RTH-only, daily reset.
- **No re-entry on same bar** as a stop-out.
