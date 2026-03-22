"""
Validate paper trades against actual market outcomes.

Fetches resolution status for all markets we traded,
computes actual PnL, and generates a performance report.
"""

import json
import logging
import sys

import requests

from src.config import GAMMA_BASE
from src.data.database import Database

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def resolve_market(session: requests.Session, market_id: str) -> dict | None:
    """Fetch current market state from Gamma API."""
    try:
        resp = session.get(f"{GAMMA_BASE}/markets/{market_id}", timeout=15)
        resp.raise_for_status()
        data = resp.json()

        outcome = None
        outcome_prices = data.get("outcomePrices")
        if outcome_prices:
            prices = json.loads(outcome_prices) if isinstance(outcome_prices, str) else outcome_prices
            if len(prices) >= 2:
                p_yes = float(prices[0])
                p_no = float(prices[1])
                if p_yes > 0.99:
                    outcome = 1
                elif p_no > 0.99:
                    outcome = 0

        return {
            "closed": bool(data.get("closed")),
            "outcome": outcome,
            "current_price": float(prices[0]) if outcome_prices and prices else None,
            "question": data.get("question", ""),
        }
    except Exception as e:
        logger.debug("Failed to resolve %s: %s", market_id, e)
        return None


def run_validation():
    db = Database()
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    # Get all paper trades (entry only — no exit_reason yet)
    trades = db.get_all_trades()
    if trades.empty:
        print("No trades to validate.")
        return

    # Get all decisions
    decisions = db.get_decisions()
    approved = decisions[decisions["approved"] == 1] if not decisions.empty else decisions

    print("=" * 70)
    print("PAPER TRADING VALIDATION REPORT")
    print("=" * 70)

    if not approved.empty:
        print(f"\nTotal decisions logged: {len(decisions)}")
        print(f"Approved trades: {len(approved)}")
        print(f"Date range: {approved['timestamp'].min()[:10]} → {approved['timestamp'].max()[:10]}")

    # Check each traded market
    market_ids = set()
    if not trades.empty:
        market_ids.update(trades["market_id"].unique())
    if not approved.empty:
        market_ids.update(approved["market_id"].unique())

    resolved = 0
    pending = 0
    wins = 0
    losses = 0
    total_pnl = 0.0
    total_staked = 0.0
    results = []

    for mid in market_ids:
        market_info = resolve_market(session, mid)
        if market_info is None:
            pending += 1
            continue

        # Get our decision for this market
        dec_rows = approved[approved["market_id"] == mid] if not approved.empty else None
        if dec_rows is None or dec_rows.empty:
            continue

        dec = dec_rows.iloc[0]
        model_prob = dec["model_prob"]
        market_price = dec["market_price"]
        edge = dec["edge"]
        stake = dec["stake_eur"]
        direction = "short" if edge < 0 else "long"

        if not market_info["closed"] or market_info["outcome"] is None:
            pending += 1
            status = "PENDING"
            pnl = None
            current = market_info.get("current_price")
            if current is not None and stake > 0:
                if direction == "long":
                    unrealized = (current - market_price) * stake
                else:
                    unrealized = (market_price - current) * stake
            else:
                unrealized = None
        else:
            resolved += 1
            outcome = market_info["outcome"]

            if direction == "long":
                pnl = (float(outcome) - market_price) * stake
            else:
                pnl = (market_price - float(outcome)) * stake

            total_pnl += pnl
            total_staked += stake

            if pnl > 0:
                wins += 1
                status = "WIN"
            else:
                losses += 1
                status = "LOSS"
            unrealized = None

        results.append({
            "market_id": mid,
            "question": (market_info.get("question") or dec.get("rationale", ""))[:55],
            "direction": direction,
            "market_price": market_price,
            "model_prob": model_prob,
            "edge": edge,
            "stake": stake,
            "status": status,
            "pnl": pnl,
            "unrealized": unrealized,
        })

    # Print results
    print(f"\n--- Trade Results ---")
    print(f"{'Status':8s} {'Dir':5s} {'Price':6s} {'Model':6s} {'Edge':7s} {'Stake':6s} {'PnL':8s} {'Question'}")
    print("-" * 100)

    for r in sorted(results, key=lambda x: x["status"]):
        pnl_str = f"{r['pnl']:+.2f}" if r["pnl"] is not None else "pending"
        if r["unrealized"] is not None:
            pnl_str = f"({r['unrealized']:+.2f})"
        print(
            f"{r['status']:8s} {r['direction']:5s} {r['market_price']:.3f}  "
            f"{r['model_prob']:.3f}  {r['edge']:+.3f}  {r['stake']:.2f}  "
            f"{pnl_str:>8s}  {r['question']}"
        )

    # Summary
    print(f"\n--- Summary ---")
    print(f"  Markets resolved: {resolved}")
    print(f"  Markets pending:  {pending}")
    if resolved > 0:
        win_rate = wins / resolved
        print(f"  Wins:             {wins} ({win_rate:.0%})")
        print(f"  Losses:           {losses} ({1-win_rate:.0%})")
        print(f"  Total staked:     €{total_staked:.2f}")
        print(f"  Total PnL:        €{total_pnl:+.2f}")
        roi = total_pnl / total_staked * 100 if total_staked > 0 else 0
        print(f"  ROI:              {roi:+.1f}%")

        # Statistical significance
        if resolved >= 10:
            import numpy as np
            from scipy import stats
            pnls = [r["pnl"] for r in results if r["pnl"] is not None]
            t_stat, p_value = stats.ttest_1samp(pnls, 0)
            print(f"\n  t-statistic:      {t_stat:.3f}")
            print(f"  p-value:          {p_value:.4f}")
            print(f"  Significant:      {'YES' if p_value < 0.05 else 'NO'} (α=0.05)")
    else:
        print("  No markets resolved yet — check back later.")

    # Verdict
    print(f"\n--- Verdict ---")
    if resolved < 10:
        print("  ⏳ Not enough resolved trades yet. Keep running paper trading.")
    elif total_pnl > 0 and wins / resolved > 0.5:
        print("  ✓ Model is profitable on live data. Consider going live with small stakes.")
    elif total_pnl > 0:
        print("  ~ Model is profitable but win rate is low. Monitor for another week.")
    else:
        print("  ✗ Model is not profitable on live data. Do NOT go live. Re-train needed.")


if __name__ == "__main__":
    run_validation()
