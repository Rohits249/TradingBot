"""CLI entrypoint: python -m tradingbot.backtest.run --ticker SOXL ..."""
from __future__ import annotations

import json
from pathlib import Path

import click

from ..config import Config
from ..data.loader import load_bars
from ..strategy.indicators import with_indicators
from ..strategy.rules import compute_signals
from .engine import run_backtest


@click.command()
@click.option("--ticker", default=None, help="Override ticker from config.")
@click.option("--start", required=True, help="YYYY-MM-DD")
@click.option("--end", required=True, help="YYYY-MM-DD")
@click.option("--config", "config_path", default="config/default.yaml")
@click.option("--source", default=None, help="yfinance | alpaca (default: env BAR_SOURCE or yfinance)")
@click.option("--out", "out_path", default="results/last_run.json")
def main(ticker: str | None, start: str, end: str, config_path: str, source: str | None, out_path: str) -> None:
    cfg = Config.from_yaml(config_path)
    sym = ticker or cfg.ticker

    click.echo(f"Loading {sym} {start}..{end} (source={source or 'env/default'})")
    bars = load_bars(sym, start, end, interval="5m", source=source)
    click.echo(f"  {len(bars)} bars loaded")

    with_ind = with_indicators(bars, cfg.ema_fast, cfg.ema_slow, cfg.vol_ma)
    with_sig = compute_signals(with_ind, cfg)
    result = run_backtest(with_sig, cfg)

    summary = result.summary()
    click.echo(json.dumps(summary, indent=2, default=str))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "ticker": sym,
                "start": start,
                "end": end,
                "summary": summary,
                "trades": [
                    {
                        "entry_time": str(t.entry_time),
                        "entry_price": t.entry_price,
                        "exit_time": str(t.exit_time),
                        "exit_price": t.exit_price,
                        "shares": t.shares,
                        "stop_price": t.stop_price,
                        "exit_reason": t.exit_reason,
                        "pnl": t.pnl,
                    }
                    for t in result.trades
                ],
            },
            f,
            indent=2,
        )
    click.echo(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
