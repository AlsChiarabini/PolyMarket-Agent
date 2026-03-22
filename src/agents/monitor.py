"""Monitor Agent: re-evaluates open positions and generates exit signals."""

import logging

from src.agents.portfolio import Portfolio
from src.agents.quant import QuantAgent
from src.config import (
    MONITOR_MAX_LOSS_PCT,
    MONITOR_PROFIT_TARGET_STD,
    MONITOR_REVERSAL_THRESHOLD,
)

logger = logging.getLogger(__name__)


class MonitorAgent:
    """
    Re-evaluates open positions and generates exit signals.
    Exit reasons:
    - model_reversal: model probability dropped significantly
    - target_reached: price reached our estimate (edge consumed)
    - stop_loss: unrealized loss exceeded threshold
    """

    def __init__(
        self,
        quant: QuantAgent,
        reversal_threshold: float = MONITOR_REVERSAL_THRESHOLD,
        profit_target_std: float = MONITOR_PROFIT_TARGET_STD,
        max_loss_pct: float = MONITOR_MAX_LOSS_PCT,
    ):
        self.quant = quant
        self.reversal_threshold = reversal_threshold
        self.profit_target_std = profit_target_std
        self.max_loss_pct = max_loss_pct

    def check_positions(self, portfolio: Portfolio) -> list[dict]:
        """Check all open positions and return exit signals."""
        exits = []

        for pos in portfolio.open_positions:
            analysis = self.quant.analyze(pos.market)

            if analysis is None:
                # Can't re-evaluate — keep position
                continue

            new_prob = analysis["model_prob"]
            new_std = analysis["model_std"]

            # YES price for comparisons (model outputs YES probability)
            yes_price = pos.current_price if pos.direction == "long" else 1 - pos.current_price

            # Model reversal: model no longer supports our direction
            if pos.direction == "long":
                reversed_ = new_prob < pos.entry_prob * self.reversal_threshold
            else:
                # Short: we entered because model_prob < market_price
                # Reversal = model now thinks YES is likely (prob rose significantly)
                reversed_ = new_prob > pos.entry_prob / self.reversal_threshold

            if reversed_:
                exits.append({
                    "position": pos,
                    "action": "EXIT",
                    "reason": "model_reversal",
                    "new_prob": new_prob,
                    "entry_prob": pos.entry_prob,
                    "market_id": pos.market_id,
                })
                logger.info(
                    "Monitor EXIT (reversal): %s | prob %.3f -> %.3f",
                    pos.market.get("question", "?")[:40], pos.entry_prob, new_prob,
                )
                continue

            # Take profit: price reached our estimate (edge consumed)
            if pos.direction == "long":
                target_hit = yes_price > new_prob - new_std * self.profit_target_std
            else:
                # Short: profit when YES price drops to model estimate
                target_hit = yes_price < new_prob + new_std * self.profit_target_std

            if target_hit:
                exits.append({
                    "position": pos,
                    "action": "EXIT",
                    "reason": "target_reached",
                    "new_prob": new_prob,
                    "current_price": pos.current_price,
                    "market_id": pos.market_id,
                })
                logger.info(
                    "Monitor EXIT (target): %s | yes_price %.3f | target %.3f",
                    pos.market.get("question", "?")[:40],
                    yes_price, new_prob + (new_std if pos.direction == "short" else -new_std),
                )
                continue

            # Stop loss: unrealized loss exceeded threshold
            if pos.unrealized_pnl < -self.max_loss_pct * pos.stake:
                exits.append({
                    "position": pos,
                    "action": "EXIT",
                    "reason": "stop_loss",
                    "unrealized_pnl": pos.unrealized_pnl,
                    "market_id": pos.market_id,
                })
                logger.info(
                    "Monitor EXIT (stop_loss): %s | loss %.2f > %.2f limit",
                    pos.market.get("question", "?")[:40],
                    pos.unrealized_pnl, -self.max_loss_pct * pos.stake,
                )

        return exits
