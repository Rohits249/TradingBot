"""Historical bar loader.

Source is picked by the `source` arg or the BAR_SOURCE env var:
  - "yfinance" (default): free, ~60-day intraday limit
  - "alpaca": free with signup, multi-year intraday history (IEX feed)
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd

CACHE_DIR = Path("data_cache")


def _cache_path(ticker: str, interval: str, start: str, end: str, source: str) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    tag = "" if source == "yfinance" else f"_{source}"
    return CACHE_DIR / f"{ticker}_{interval}_{start}_{end}{tag}.parquet"


def load_bars(
    ticker: str,
    start: str | datetime,
    end: str | datetime,
    interval: str = "5m",
    use_cache: bool = True,
    source: str | None = None,
) -> pd.DataFrame:
    """Return RTH-only bars indexed by tz-aware America/New_York timestamps.

    Columns: open, high, low, close, volume (lowercase).
    """
    src = (source or os.environ.get("BAR_SOURCE") or "yfinance").lower()
    cache = _cache_path(ticker, interval, str(start), str(end), src)
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    if src == "alpaca":
        from tradingbot.data.alpaca_loader import load_bars_alpaca

        df = load_bars_alpaca(ticker, start, end, interval=interval)
        df.to_parquet(cache)
        return df

    if src != "yfinance":
        raise ValueError(f"Unknown bar source {src!r}; use 'yfinance' or 'alpaca'")

    import yfinance as yf

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        prepost=False,
        progress=False,
    )
    if raw.empty:
        raise ValueError(f"No data returned for {ticker} {start}..{end}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(
        columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )[["open", "high", "low", "close", "volume"]]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df.index = df.index.tz_convert("America/New_York")

    # RTH filter only for intraday minute bars (daily/hourly bars represent
    # whole sessions and may be stamped outside 09:30–16:00).
    if interval.endswith("m"):
        t = df.index.time
        rth = (t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())
        df = df.loc[rth]

    df.to_parquet(cache)
    return df
