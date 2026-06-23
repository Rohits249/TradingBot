"""CLI: python -m tradingbot.backtest.walkforward_cli ..."""
from __future__ import annotations

import json
from pathlib import Path

import click
import yaml

from ..config import Config
from ..data.loader import load_bars
from .walkforward import simple_split, walk_forward


@click.command()
@click.option("--ticker", default=None)
@click.option("--start", required=True)
@click.option("--end", required=True)
@click.option("--config", "config_path", default="config/default.yaml")
@click.option("--grid", "grid_path", required=True,
              help="YAML file mapping Config field names to lists of values.")
@click.option("--mode", type=click.Choice(["rolling", "simple"]), default="rolling")
@click.option("--train-days", type=int, default=60)
@click.option("--test-days", type=int, default=20)
@click.option("--step-days", type=int, default=None)
@click.option("--train-frac", type=float, default=0.7, help="Used only when --mode=simple.")
@click.option("--metric", default="profit_factor",
              help="One of: profit_factor, total_pnl, win_rate, avg_win, avg_loss.")
@click.option("--source", default=None, help="yfinance | alpaca")
@click.option("--out", "out_path", default="results/walkforward.json")
def main(ticker, start, end, config_path, grid_path, mode, train_days, test_days,
         step_days, train_frac, metric, source, out_path):
    cfg = Config.from_yaml(config_path)
    sym = ticker or cfg.ticker

    with open(grid_path) as f:
        param_grid = yaml.safe_load(f) or {}

    click.echo(f"Loading {sym} {start}..{end} (source={source or 'env/default'})")
    bars = load_bars(sym, start, end, interval="5m", source=source)
    click.echo(f"  {len(bars)} bars loaded")
    click.echo(f"Param grid: {param_grid}")

    if mode == "simple":
        result = simple_split(bars, cfg, param_grid, train_frac=train_frac, metric=metric)
    else:
        result = walk_forward(
            bars, cfg, param_grid,
            train_days=train_days, test_days=test_days,
            step_days=step_days, metric=metric,
        )

    summary = result.oos_summary()
    click.echo("\n=== OOS summary ===")
    click.echo(json.dumps(summary, indent=2, default=str))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "ticker": sym,
                "mode": mode,
                "metric": metric,
                "oos_summary": summary,
                "windows": [
                    {
                        "train_start": str(w.train_start),
                        "train_end": str(w.train_end),
                        "test_start": str(w.test_start),
                        "test_end": str(w.test_end),
                        "best_params": w.best_params,
                        "is_metric": w.is_metric,
                        "oos_summary": w.oos_summary,
                        "oos_trade_count": len(w.oos_trades),
                    }
                    for w in result.windows
                ],
            },
            f,
            indent=2,
        )
    click.echo(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
