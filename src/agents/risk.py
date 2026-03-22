"""Risk Agent: protects the bankroll with uncertainty-aware approval."""

import logging

from src.agents.portfolio import Portfolio
from src.config import MAX_CATEGORY_EXPOSURE_PCT, MAX_EXPOSURE_PCT, MIN_EDGE_STD
from src.utils.kelly import compute_kelly_stake

logger = logging.getLogger(__name__)


class RiskAgent:
    """
    Protects the bankroll. Can block any trade, even with positive edge.
    Supports both long YES and short YES (buy NO) directions.
    """

    def __init__(
        self,
        max_exposure_pct: float = MAX_EXPOSURE_PCT,
        min_edge_std: float = MIN_EDGE_STD,
        max_category_pct: float = MAX_CATEGORY_EXPOSURE_PCT,
        min_abs_edge: float = 0.03,
    ):
        self.max_exposure_pct = max_exposure_pct
        self.min_edge_std = min_edge_std
        self.max_category_pct = max_category_pct
        self.min_abs_edge = min_abs_edge

    def approve(self, signal: dict, portfolio: Portfolio) -> dict:
        """
        Evaluate a signal for risk approval.
        Returns dict with 'approved', 'direction', 'reasons', 'stake_eur'.
        """
        reasons = []
        edge = signal.get("edge", 0)
        abs_edge = abs(edge)
        model_std = signal.get("model_std", 0.5)
        model_prob = signal.get("model_prob", 0.5)
        market_price = signal.get("market_price", 0.5)

        # Determine direction
        direction = "long" if edge > 0 else "short"

        # 1. Absolute edge minimum
        if abs_edge < self.min_abs_edge:
            reasons.append(f"abs_edge {abs_edge:.3f} < {self.min_abs_edge} min")

        # 2. Edge must exceed min_edge_std standard deviations
        edge_in_std = abs_edge / (model_std + 1e-8)
        if edge_in_std < self.min_edge_std:
            reasons.append(f"edge {edge_in_std:.1f} std < {self.min_edge_std} std required")

        # 3. Conservative probability check (direction-aware)
        if direction == "long":
            conservative_prob = model_prob - model_std
            if conservative_prob <= market_price:
                reasons.append(
                    f"conservative_prob {conservative_prob:.3f} <= market_price {market_price:.3f}"
                )
            entry_price = market_price
            kelly_prob = conservative_prob
        else:
            # Short: buying NO token
            conservative_prob_no = (1 - model_prob) - model_std
            market_price_no = 1 - market_price
            if conservative_prob_no <= market_price_no:
                reasons.append(
                    f"conservative_prob_no {conservative_prob_no:.3f} <= market_price_no {market_price_no:.3f}"
                )
            entry_price = market_price_no
            kelly_prob = conservative_prob_no

        # 4. Total portfolio exposure
        if portfolio.total_exposure > self.max_exposure_pct * portfolio.capital:
            reasons.append(
                f"portfolio exposure {portfolio.total_exposure:.2f} > "
                f"{self.max_exposure_pct * portfolio.capital:.2f} limit"
            )

        # 5. Category concentration
        category = signal.get("market", {}).get("category", "")
        cat_exp = portfolio.category_exposure(category)
        cat_limit = self.max_category_pct * portfolio.capital
        if cat_exp > cat_limit:
            reasons.append(
                f"category '{category}' exposure {cat_exp:.2f} > {cat_limit:.2f} limit"
            )

        # 6. Minimum capital check
        if portfolio.capital < 1.0:
            reasons.append("capital below minimum (1.0)")

        if reasons:
            logger.debug("Risk DENIED: %s", "; ".join(reasons))
            return {**signal, "approved": False, "direction": direction,
                    "reasons": reasons, "stake_eur": 0}

        # Kelly sizing
        stake = compute_kelly_stake(
            model_prob=kelly_prob,
            entry_price=entry_price,
            bankroll=portfolio.capital,
        )

        if stake <= 0:
            reasons.append("Kelly stake is zero")
            return {**signal, "approved": False, "direction": direction,
                    "reasons": reasons, "stake_eur": 0}

        logger.info(
            "Risk APPROVED [%s]: %s | stake=%.2f | edge=%.3f (%.1f std)",
            direction.upper(),
            signal.get("market", {}).get("question", "?")[:50],
            stake, edge, edge_in_std,
        )

        return {**signal, "approved": True, "direction": direction,
                "reasons": [], "stake_eur": stake}
