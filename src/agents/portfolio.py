"""Portfolio state tracking."""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Position:
    market_id: str
    market: dict
    entry_price: float
    current_price: float
    entry_prob: float
    entry_std: float
    stake: float
    entered_at: str
    direction: str = "long"  # "long" = buy YES, "short" = buy NO
    category: str = ""
    trade_id: int | None = None

    @property
    def unrealized_pnl(self) -> float:
        if self.direction == "long":
            return (self.current_price - self.entry_price) * self.stake
        else:
            # Short: profit when YES price goes down
            return (self.entry_price - self.current_price) * self.stake


class Portfolio:
    """Tracks open positions and capital."""

    def __init__(self, initial_capital: float = 50.0):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.open_positions: list[Position] = []
        self._closed_pnl = 0.0

    @property
    def total_exposure(self) -> float:
        return sum(p.stake for p in self.open_positions)

    @property
    def total_equity(self) -> float:
        return self.capital + sum(p.stake + p.unrealized_pnl for p in self.open_positions)

    def category_exposure(self, category: str) -> float:
        return sum(p.stake for p in self.open_positions if p.category == category)

    def open_position(self, order: dict, trade_id: int | None = None):
        direction = order.get("direction", "long")
        market_price = order["market_price"]

        # Entry price depends on direction
        if direction == "long":
            entry_price = market_price
        else:
            entry_price = 1 - market_price  # buying NO at (1 - YES price)

        pos = Position(
            market_id=order["market"]["market_id"],
            market=order["market"],
            entry_price=entry_price,
            current_price=entry_price,
            entry_prob=order["model_prob"],
            entry_std=order["model_std"],
            stake=order["stake_eur"],
            entered_at=pd.Timestamp.now().isoformat(),
            direction=direction,
            category=order["market"].get("category", ""),
            trade_id=trade_id,
        )
        self.capital -= pos.stake
        self.open_positions.append(pos)
        return pos

    def close_position(self, market_id: str, exit_price: float, reason: str) -> dict | None:
        for i, pos in enumerate(self.open_positions):
            if pos.market_id == market_id:
                if pos.direction == "long":
                    pnl = (exit_price - pos.entry_price) * pos.stake
                else:
                    pnl = (pos.entry_price - exit_price) * pos.stake

                self.capital += pos.stake + pnl
                self._closed_pnl += pnl
                self.open_positions.pop(i)
                return {
                    "market_id": market_id,
                    "trade_id": pos.trade_id,
                    "entry_price": pos.entry_price,
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "stake": pos.stake,
                    "direction": pos.direction,
                    "reason": reason,
                    "entered_at": pos.entered_at,
                    "exited_at": pd.Timestamp.now().isoformat(),
                }
        return None

    def load_from_db(self, open_trades: list[dict]):
        """Restore open positions from database rows."""
        for t in open_trades:
            market = {
                "market_id": t["market_id"],
                "question": t.get("question", ""),
                "category": t.get("category", ""),
                "condition_id": t.get("condition_id"),
                "end_date": t.get("end_date"),
                "token_id_yes": t.get("token_id_yes"),
                "token_id_no": t.get("token_id_no"),
                "total_volume": t.get("total_volume", 0),
            }
            pos = Position(
                market_id=t["market_id"],
                market=market,
                entry_price=t["entry_price"],
                current_price=t["entry_price"],
                entry_prob=t["model_prob"],
                entry_std=t["model_std"],
                stake=t["stake_eur"],
                entered_at=t["entered_at"],
                direction=t.get("direction", "long"),
                category=t.get("category", ""),
                trade_id=t["id"],
            )
            self.capital -= pos.stake
            self.open_positions.append(pos)

    def update_prices(self, price_updates: dict[str, float]):
        """Update current prices for open positions."""
        for pos in self.open_positions:
            if pos.market_id in price_updates:
                pos.current_price = price_updates[pos.market_id]

    def summary(self) -> dict:
        return {
            "capital": round(self.capital, 2),
            "total_equity": round(self.total_equity, 2),
            "total_exposure": round(self.total_exposure, 2),
            "open_positions": len(self.open_positions),
            "closed_pnl": round(self._closed_pnl, 2),
            "return_pct": round((self.total_equity / self.initial_capital - 1) * 100, 2),
        }
