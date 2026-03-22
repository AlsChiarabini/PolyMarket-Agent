"""Orchestrator Agent: coordinates the full trading cycle."""

import logging

import pandas as pd

from src.agents.executor import ExecutorAgent
from src.agents.monitor import MonitorAgent
from src.agents.portfolio import Portfolio
from src.agents.quant import QuantAgent
from src.agents.risk import RiskAgent
from src.agents.scout import ScoutAgent
from src.data.database import Database

logger = logging.getLogger(__name__)


class OrchestratorAgent:
    """
    Coordinates the full trading cycle:
    1. Monitor existing positions (exits)
    2. Scout new opportunities
    3. Quant analysis
    4. Risk approval
    5. Execution
    6. Log everything
    """

    def __init__(
        self,
        scout: ScoutAgent,
        quant: QuantAgent,
        risk: RiskAgent,
        monitor: MonitorAgent,
        executor: ExecutorAgent,
        db: Database,
        portfolio: Portfolio,
    ):
        self.scout = scout
        self.quant = quant
        self.risk = risk
        self.monitor = monitor
        self.executor = executor
        self.db = db
        self.portfolio = portfolio

    def run_cycle(self) -> dict:
        """Run one full trading cycle. Returns cycle summary."""
        cycle_stats = {
            "exits": 0,
            "opportunities": 0,
            "signals": 0,
            "approved": 0,
            "executed": 0,
            "denied": 0,
        }

        # ── Phase 0: Update current prices for open positions ──
        if self.portfolio.open_positions:
            self._update_live_prices()

        # ── Phase 1: Monitor open positions ──
        exits = self.monitor.check_positions(self.portfolio)
        for exit_signal in exits:
            self.executor.exit_position(exit_signal)
            self.db.log_decision({
                "market_id": exit_signal["market_id"],
                "timestamp": pd.Timestamp.now().isoformat(),
                "model_prob": exit_signal.get("new_prob"),
                "approved": True,
                "rationale": f"EXIT: {exit_signal['reason']}",
                "model_version": self.quant.model.version,
            })
            cycle_stats["exits"] += 1

        # ── Phase 2: Scout new markets ──
        opportunities = self.scout.run()
        cycle_stats["opportunities"] = len(opportunities)

        # ── Phase 3: Quant analysis ──
        signals = []
        for market in opportunities:
            signal = self.quant.analyze(market)
            if signal is not None:
                signals.append(signal)
        cycle_stats["signals"] = len(signals)

        # Sort by absolute edge strength (best first, supports both long and short)
        signals.sort(key=lambda s: abs(s.get("edge_in_std", 0)), reverse=True)

        # ── Phase 4: Risk approval + execution ──
        open_market_ids = {p.market_id for p in self.portfolio.open_positions}
        for signal in signals:
            if signal["market"]["market_id"] in open_market_ids:
                continue
            decision = self.risk.approve(signal, self.portfolio)
            rationale = self._build_rationale(signal, decision)

            if decision["approved"]:
                decision["rationale"] = rationale
                self.executor.place(decision)
                cycle_stats["approved"] += 1
                cycle_stats["executed"] += 1
            else:
                cycle_stats["denied"] += 1

            # Ensure market exists in DB before logging
            mkt = signal["market"]
            if not self.db.get_market(mkt["market_id"]):
                self.db.upsert_market({
                    "market_id": mkt["market_id"],
                    "condition_id": mkt.get("condition_id"),
                    "question": mkt.get("question", ""),
                    "category": mkt.get("category"),
                    "end_date": mkt.get("end_date"),
                    "outcome": None,
                    "total_volume": mkt.get("total_volume", 0),
                    "token_id_yes": mkt.get("token_id_yes"),
                    "token_id_no": mkt.get("token_id_no"),
                })

            self.db.log_decision({
                "market_id": mkt["market_id"],
                "timestamp": pd.Timestamp.now().isoformat(),
                "model_prob": signal["model_prob"],
                "model_std": signal["model_std"],
                "market_price": signal["market_price"],
                "edge": signal["edge"],
                "approved": decision["approved"],
                "stake_eur": decision.get("stake_eur", 0),
                "rationale": rationale,
                "model_version": self.quant.model.version,
            })

        # ── Summary ──
        portfolio_summary = self.portfolio.summary()
        logger.info(
            "Cycle complete: %d exits, %d opportunities, %d signals, %d approved, %d denied | %s",
            cycle_stats["exits"], cycle_stats["opportunities"],
            cycle_stats["signals"], cycle_stats["approved"], cycle_stats["denied"],
            portfolio_summary,
        )

        return {**cycle_stats, "portfolio": portfolio_summary}

    def _update_live_prices(self):
        """Fetch current YES prices for all open positions from the Gamma API."""
        import json
        import requests
        from src.config import GAMMA_BASE

        for pos in self.portfolio.open_positions:
            try:
                resp = requests.get(
                    f"{GAMMA_BASE}/markets/{pos.market_id}",
                    timeout=10,
                )
                resp.raise_for_status()
                data = resp.json()
                outcome_prices = data.get("outcomePrices")
                if outcome_prices:
                    prices = json.loads(outcome_prices) if isinstance(outcome_prices, str) else outcome_prices
                    yes_price = float(prices[0])
                    if pos.direction == "short":
                        pos.current_price = 1 - yes_price
                    else:
                        pos.current_price = yes_price
                    logger.info(
                        "Price update: %s | entry=%.3f current=%.3f pnl=%.4f",
                        pos.market.get("question", "?")[:40],
                        pos.entry_price, pos.current_price, pos.unrealized_pnl,
                    )
            except Exception as e:
                logger.warning("Failed to update price for %s: %s", pos.market_id, e)

    def _build_rationale(self, signal: dict, decision: dict) -> str:
        """Build human-readable rationale for a decision."""
        base = (
            f"Market: {signal['market'].get('question', '?')}\n"
            f"Price: {signal['market_price']:.3f} | "
            f"Model: {signal['model_prob']:.3f} +/- {signal['model_std']:.3f} | "
            f"Edge: {signal['edge']:.3f} ({signal['edge_in_std']:.1f} std)\n"
            f"Decision: {'BUY ' + decision.get('direction', 'long').upper() if decision['approved'] else 'SKIP'}"
        )
        if not decision["approved"] and decision.get("reasons"):
            base += f"\nReasons: {', '.join(decision['reasons'])}"
        if decision["approved"]:
            base += f"\nStake: {decision.get('stake_eur', 0):.2f} EUR"
        return base
