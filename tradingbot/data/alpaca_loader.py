"""Alpaca Markets historical bar loader (free IEX feed, multi-year intraday history).

Requires env vars APCA_API_KEY_ID and APCA_API_SECRET_KEY. Get a free paper key at
https://alpaca.markets — no credit card required."""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd

_INTERVAL_MAP = {
    "1m": ("1", "Minute"),
    "5m": ("5", "Minute"),
    "15m": ("15", "Minute"),
    "1h": ("1", "Hour"),
    "1d": ("1", "Day"),
}


def load_bars_alpaca(
    ticker: str,
    start: str | datetime,
    end: str | datetime,
    interval: str = "5m",
) -> pd.DataFrame:
    """Return RTH-only bars indexed by tz-aware America/New_York timestamps.

    Columns: open, high, low, close, volume."""
    key = os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError(
            "Alpaca credentials missing. Set APCA_API_KEY_ID and APCA_API_SECRET_KEY "
            "(get free keys at https://alpaca.markets)."
        )

    if interval not in _INTERVAL_MAP:
        raise ValueError(f"Unsupported interval {interval!r}; use one of {list(_INTERVAL_MAP)}")

    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    amount, unit_name = _INTERVAL_MAP[interval]
    tf = TimeFrame(amount=int(amount), unit=getattr(TimeFrameUnit, unit_name))

    client = StockHistoricalDataClient(key, secret)
    req = StockBarsRequest(
        symbol_or_symbols=ticker,
        timeframe=tf,
        start=pd.Timestamp(start).to_pydatetime(),
        end=pd.Timestamp(end).to_pydatetime(),
        adjustment="raw",
        feed="iex",  # free tier
    )
    bars = client.get_stock_bars(req).df
    if bars.empty:
        raise ValueError(f"No Alpaca data for {ticker} {start}..{end}")

    # Multi-index (symbol, timestamp) — drop symbol level
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(ticker, level="symbol")

    df = bars[["open", "high", "low", "close", "volume"]].copy()
    df.index = df.index.tz_convert("America/New_York")

    # RTH filter only for intraday minute bars; daily/hourly bars represent
    # whole sessions and may be stamped outside 09:30–16:00 (e.g. 00:00 ET).
    if interval.endswith("m"):
        t = df.index.time
        rth = (t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())
        df = df.loc[rth]
    return df
