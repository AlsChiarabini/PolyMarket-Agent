"""Executor Agent: the only agent that touches the API and money."""

import logging

import pandas as pd

from src.agents.portfolio import Portfolio
from src.config import PAPER_MODE
from src.data.database import Database

logger = logging.getLogger(__name__)


class ExecutorAgent:
    """
    The only agent that places/exits orders.
    Receives pre-validated orders from the Orchestrator.
    Supports paper mode (simulation) and live mode.
    """

    def __init__(self, db: Database, portfolio: Portfolio, clob_client=None, paper_mode: bool = PAPER_MODE):
        self.db = db
        self.portfolio = portfolio
        self.client = clob_client
        self.paper_mode = paper_mode

    def place(self, order: dict) -> dict:
        """Place a new order (buy YES or NO token based on direction)."""
        direction = order.get("direction", "long")

        # Ensure market exists in DB for foreign key constraints
        market = order["market"]
        if not self.db.get_market(market["market_id"]):
            self.db.upsert_market({
                "market_id": market["market_id"],
                "condition_id": market.get("condition_id"),
                "question": market.get("question", ""),
                "category": market.get("category"),
                "created_at": None,
                "end_date": market.get("end_date"),
                "outcome": None,
                "total_volume": market.get("total_volume", 0),
                "token_id_yes": market.get("token_id_yes"),
                "token_id_no": market.get("token_id_no"),
            })

        if self.paper_mode:
            pos = self.portfolio.open_position(order)
            trade_id = self.db.insert_trade({
                "market_id": pos.market_id,
                "entered_at": pos.entered_at,
                "entry_price": pos.entry_price,
                "model_prob": order["model_prob"],
                "model_std": order["model_std"],
                "stake_eur": pos.stake,
                "rationale": order.get("rationale", ""),
                "direction": direction,
                "status": "open",
            })
            pos.trade_id = trade_id
            result = {"status": "paper", "market_id": pos.market_id,
                      "stake": pos.stake, "direction": direction}
            logger.info(
                "[PAPER] BUY %s: %s | stake=%.2f | prob=%.3f+/-%.3f",
                "YES" if direction == "long" else "NO",
                order["market"].get("question", "?")[:50],
                order["stake_eur"], order["model_prob"], order["model_std"],
            )
            return result

        # Live mode
        if not self.client:
            raise RuntimeError("Live mode requires a CLOB client")

        signed_order = self.client.create_order(
            token_id=order["market"]["token_id_yes"],
            side="BUY",
            size=order["stake_eur"],
            price=order["market_price"],
        )
        api_result = self.client.post_order(signed_order)

        pos = self.portfolio.open_position(order)
        self.db.insert_trade({
            "market_id": pos.market_id,
            "entered_at": pos.entered_at,
            "entry_price": pos.entry_price,
            "model_prob": order["model_prob"],
            "model_std": order["model_std"],
            "stake_eur": pos.stake,
            "rationale": order.get("rationale", ""),
        })

        return {"status": "live", "api_result": api_result}

    def exit_position(self, exit_signal: dict) -> dict:
        """Exit an open position."""
        pos = exit_signal["position"]
        reason = exit_signal["reason"]
        exit_price = pos.current_price

        if self.paper_mode:
            closed = self.portfolio.close_position(pos.market_id, exit_price, reason)
            if closed and closed.get("trade_id"):
                self.db.close_trade(
                    closed["trade_id"], exit_price, closed["pnl"], reason,
                )
                logger.info(
                    "[PAPER] SELL: %s | reason=%s | pnl=%.4f",
                    pos.market.get("question", "?")[:50], reason, closed["pnl"],
                )
            return {"status": "paper_exit", "closed": closed}

        # Live mode
        if not self.client:
            raise RuntimeError("Live mode requires a CLOB client")

        signed_order = self.client.create_order(
            token_id=pos.market["token_id_yes"],
            side="SELL",
            size=pos.stake,
            price=exit_price,
        )
        api_result = self.client.post_order(signed_order)

        closed = self.portfolio.close_position(pos.market_id, exit_price, reason)
        if closed:
            self.db.insert_trade({
                "market_id": pos.market_id,
                "entered_at": closed["entered_at"],
                "exited_at": closed["exited_at"],
                "exit_reason": reason,
                "entry_price": closed["entry_price"],
                "exit_price": exit_price,
                "stake_eur": closed["stake"],
                "pnl_eur": closed["pnl"],
            })

        return {"status": "live_exit", "api_result": api_result}
