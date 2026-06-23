"""Broker interface stub. Implementations will live in sibling modules:
- schwab.py (Schwab Trader API — TOS successor)
- ibkr.py   (Interactive Brokers — easier for bots)

Do NOT implement live trading until backtest + paper trading both pass."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Order:
    symbol: str
    side: str  # "buy" | "sell"
    quantity: int
    order_type: str  # "market" | "stop"
    stop_price: float | None = None


class Broker(ABC):
    @abstractmethod
    def submit(self, order: Order) -> str:
        """Return broker order id."""

    @abstractmethod
    def cancel(self, order_id: str) -> None: ...

    @abstractmethod
    def position(self, symbol: str) -> int: ...

    @abstractmethod
    def equity(self) -> float: ...
