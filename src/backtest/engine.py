"""Walk-forward backtest engine with realistic cost modeling."""

import logging

import numpy as np
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit

from src.data.features import FEATURE_NAMES
from src.models.model import PolymarketModel
from src.utils.kelly import compute_kelly_stake

logger = logging.getLogger(__name__)


def walk_forward_backtest(
    X: np.ndarray,
    y: np.ndarray,
    market_meta: list[dict],
    n_splits: int = 5,
) -> dict:
    """
    Walk-forward backtest with expanding training window.
    Returns aggregated metrics across all folds.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_equity = [1.0]
    all_trades = []
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Skip folds with only one class
        if len(set(y_train)) < 2:
            logger.warning("Fold %d: only one class in training set, skipping", fold)
            fold_metrics.append({"brier_score": None, "skipped": True})
            continue

        model = PolymarketModel()
        model.fit(X_train, y_train, feature_names=FEATURE_NAMES)

        probs, stds = model.predict_with_uncertainty(X_test)

        # Build market data for simulation using actual metadata
        sim_markets = []
        for i, idx in enumerate(test_idx):
            meta = market_meta[idx] if idx < len(market_meta) else {}
            market_price = float(meta.get("price_at_eval", X_test[i, 0]))
            sim_markets.append({
                "price": market_price,
                "spread": 0.02,
                "volume_24h": 10000,
            })

        equity, trades = simulate_trading(
            probs, stds, y_test, sim_markets, initial_equity=all_equity[-1]
        )

        all_equity.extend(equity[1:])
        all_trades.extend(trades)

        fold_eval = model.evaluate(X_test, y_test)
        fold_metrics.append(fold_eval)
        logger.info(
            "Fold %d: %d trades, equity=%.4f, brier=%.4f (baseline=%.4f, skill=%.4f)",
            fold, len(trades), equity[-1], fold_eval["brier_score"],
            fold_eval.get("baseline_brier", 0), fold_eval.get("brier_skill", 0),
        )

    metrics = compute_metrics(all_equity, all_trades)
    edge_validation = validate_edge(all_trades)
    bootstrap = bootstrap_equity(all_trades)

    return {
        "metrics": metrics,
        "edge_validation": edge_validation,
        "bootstrap": bootstrap,
        "fold_metrics": fold_metrics,
        "equity_curve": all_equity,
        "trades": all_trades,
        "n_folds": n_splits,
    }


def estimate_slippage(stake: float, volume_24h: float) -> float:
    """Market impact approximation: sqrt(stake/volume)."""
    return 0.01 * np.sqrt(stake / (volume_24h + 1e-8))


def simulate_trading(
    probs: np.ndarray,
    stds: np.ndarray,
    outcomes: np.ndarray,
    market_data: list[dict],
    initial_equity: float = 1.0,
    min_edge: float = 0.03,
    min_edge_std: float = 1.5,
) -> tuple[list[float], list[dict]]:
    """
    Simulate trading with calibration-aware entry criteria.

    Entry when BOTH:
    - absolute edge > min_edge (3 cents minimum)
    - edge > min_edge_std * model_uncertainty

    Supports both long (buy YES) and short (buy NO) positions.
    """
    equity = [initial_equity]
    trades = []

    for prob, std, outcome, market in zip(probs, stds, outcomes, market_data):
        market_price = market["price"]
        spread = market["spread"]
        volume_24h = market["volume_24h"]

        # Edge: model prediction vs market price
        edge = prob - market_price

        # Check minimum edge thresholds
        abs_edge = abs(edge)
        if abs_edge < min_edge:
            continue
        if abs_edge < min_edge_std * std:
            continue

        # Determine direction
        if edge > 0:
            # Long YES: model thinks outcome more likely than market price
            conservative_prob = prob - std
            if conservative_prob <= market_price:
                continue

            preliminary_stake = compute_kelly_stake(
                conservative_prob, market_price, equity[-1]
            )
            if preliminary_stake <= 0:
                continue

            slippage = estimate_slippage(preliminary_stake, volume_24h)
            actual_entry = market_price + spread / 2 + slippage
            if actual_entry >= 0.99:
                continue

            stake = compute_kelly_stake(conservative_prob, actual_entry, equity[-1])
            if stake <= 0:
                continue

            pnl = (float(outcome) - actual_entry) * stake
        else:
            # Short YES (buy NO): model thinks outcome less likely than market
            conservative_prob_no = (1 - prob) - std
            market_price_no = 1 - market_price
            if conservative_prob_no <= market_price_no:
                continue

            preliminary_stake = compute_kelly_stake(
                conservative_prob_no, market_price_no, equity[-1]
            )
            if preliminary_stake <= 0:
                continue

            slippage = estimate_slippage(preliminary_stake, volume_24h)
            actual_entry_no = market_price_no + spread / 2 + slippage
            if actual_entry_no >= 0.99:
                continue

            stake = compute_kelly_stake(conservative_prob_no, actual_entry_no, equity[-1])
            if stake <= 0:
                continue

            pnl = (float(1 - outcome) - actual_entry_no) * stake

        equity.append(equity[-1] + pnl)
        trades.append({
            "prob": float(prob),
            "std": float(std),
            "market_price": float(market_price),
            "direction": "long" if edge > 0 else "short",
            "entry": float(actual_entry if edge > 0 else actual_entry_no),
            "outcome": int(outcome),
            "pnl": float(pnl),
            "stake": float(stake),
            "slippage": float(slippage),
            "edge": float(edge),
            "edge_in_std": float(abs_edge / (std + 1e-8)),
        })

    return equity, trades


def compute_metrics(equity_curve: list, trades: list, risk_free: float = 0.0) -> dict:
    """Compute comprehensive trading metrics."""
    eq = np.array(equity_curve)

    if len(eq) < 2 or len(trades) == 0:
        return {"error": "insufficient data", "total_trades": 0}

    log_ret = np.log(eq[1:] / eq[:-1])
    log_ret = log_ret[np.isfinite(log_ret)]

    if len(log_ret) == 0:
        return {"error": "no valid returns", "total_trades": len(trades)}

    # Sharpe Ratio (annualized, 252 trading days)
    sharpe = (log_ret.mean() - risk_free) / (log_ret.std() + 1e-8) * np.sqrt(252)

    # Max Drawdown
    rolling_max = np.maximum.accumulate(eq)
    drawdown = (eq - rolling_max) / (rolling_max + 1e-8)
    max_dd = drawdown.min()

    # Calmar Ratio
    n_periods = len(eq)
    ann_return = (eq[-1] / eq[0]) ** (252 / max(n_periods, 1)) - 1
    calmar = ann_return / (abs(max_dd) + 1e-8)

    # Win/Loss analysis
    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    win_rate = len(wins) / len(pnls)
    profit_factor = sum(wins) / (abs(sum(losses)) + 1e-8)

    # Average edge
    avg_edge = np.mean([abs(t.get("edge", 0)) for t in trades])

    # Direction breakdown
    longs = [t for t in trades if t.get("direction") == "long"]
    shorts = [t for t in trades if t.get("direction") == "short"]

    return {
        "sharpe": round(float(sharpe), 3),
        "max_drawdown": round(float(max_dd), 3),
        "calmar": round(float(calmar), 3),
        "win_rate": round(float(win_rate), 3),
        "profit_factor": round(float(profit_factor), 3),
        "total_trades": len(trades),
        "long_trades": len(longs),
        "short_trades": len(shorts),
        "total_pnl": round(float(sum(pnls)), 4),
        "avg_pnl": round(float(np.mean(pnls)), 4),
        "final_equity": round(float(eq[-1]), 4),
        "return_pct": round(float((eq[-1] / eq[0] - 1) * 100), 2),
        "avg_edge": round(float(avg_edge), 4),
        "avg_slippage": round(float(np.mean([t.get("slippage", 0) for t in trades])), 4),
    }


def validate_edge(trades: list, confidence: float = 0.95) -> dict:
    """
    Statistical test: is mean PnL significantly different from zero?
    Uses one-sample t-test. p_value < 0.05 means the edge is real.
    """
    pnls = [t["pnl"] for t in trades]
    if len(pnls) < 10:
        return {"significant": False, "reason": "too few trades (<10)"}

    pnls_arr = np.array(pnls)
    t_stat, p_value = stats.ttest_1samp(pnls_arr, 0)

    return {
        "t_statistic": round(float(t_stat), 3),
        "p_value": round(float(p_value), 4),
        "significant": bool(p_value < (1 - confidence)),
        "mean_pnl": round(float(np.mean(pnls_arr)), 4),
        "std_pnl": round(float(np.std(pnls_arr, ddof=1)), 4),
        "n_trades": len(pnls),
        "confidence_interval_95": [
            round(float(np.mean(pnls_arr) - 1.96 * np.std(pnls_arr, ddof=1) / np.sqrt(len(pnls_arr))), 4),
            round(float(np.mean(pnls_arr) + 1.96 * np.std(pnls_arr, ddof=1) / np.sqrt(len(pnls_arr))), 4),
        ],
    }


def bootstrap_equity(trades: list, n_bootstrap: int = 1000) -> dict:
    """
    Bootstrap distribution of final equity.
    Shows 5th, 50th, 95th percentile and probability of positive return.
    """
    pnls = np.array([t["pnl"] for t in trades])
    if len(pnls) < 5:
        return {"error": "too few trades for bootstrap"}

    rng = np.random.RandomState(42)
    final_equities = []
    for _ in range(n_bootstrap):
        sample = rng.choice(pnls, size=len(pnls), replace=True)
        final_equities.append(1.0 + np.sum(sample))

    final_equities = np.array(final_equities)
    percentiles = np.percentile(final_equities, [5, 25, 50, 75, 95])

    return {
        "p5": round(float(percentiles[0]), 4),
        "p25": round(float(percentiles[1]), 4),
        "p50": round(float(percentiles[2]), 4),
        "p75": round(float(percentiles[3]), 4),
        "p95": round(float(percentiles[4]), 4),
        "prob_positive": round(float(np.mean(final_equities > 1.0)), 3),
        "mean_equity": round(float(np.mean(final_equities)), 4),
        "std_equity": round(float(np.std(final_equities)), 4),
    }
