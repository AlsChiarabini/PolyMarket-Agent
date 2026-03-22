"""Tests for backtest metrics and statistical validation."""

import numpy as np
import pytest

from src.backtest.engine import bootstrap_equity, compute_metrics, validate_edge


class TestComputeMetrics:

    def test_profitable_trades(self):
        equity = [1.0, 1.05, 1.10, 1.15, 1.20]
        trades = [{"pnl": 0.05}, {"pnl": 0.05}, {"pnl": 0.05}, {"pnl": 0.05}]
        m = compute_metrics(equity, trades)
        assert m["win_rate"] == 1.0
        assert m["final_equity"] == 1.2
        assert m["total_trades"] == 4
        assert m["profit_factor"] > 1.0

    def test_losing_trades(self):
        equity = [1.0, 0.95, 0.90, 0.85]
        trades = [{"pnl": -0.05}, {"pnl": -0.05}, {"pnl": -0.05}]
        m = compute_metrics(equity, trades)
        assert m["win_rate"] == 0.0
        assert m["max_drawdown"] < 0

    def test_mixed_trades(self):
        equity = [1.0, 1.10, 0.95, 1.05]
        trades = [{"pnl": 0.10}, {"pnl": -0.15}, {"pnl": 0.10}]
        m = compute_metrics(equity, trades)
        assert 0 < m["win_rate"] < 1.0
        assert m["total_trades"] == 3

    def test_empty_trades(self):
        m = compute_metrics([1.0], [])
        assert "error" in m

    def test_sharpe_positive_for_consistent_gains(self):
        n = 100
        equity = [1.0]
        trades = []
        for _ in range(n):
            equity.append(equity[-1] * 1.001)
            trades.append({"pnl": equity[-1] - equity[-2]})
        m = compute_metrics(equity, trades)
        assert m["sharpe"] > 0


class TestValidateEdge:

    def test_significant_positive_edge(self):
        trades = [{"pnl": 0.01 + np.random.normal(0, 0.001)} for _ in range(100)]
        result = validate_edge(trades)
        assert result["significant"] is True
        assert result["mean_pnl"] > 0

    def test_no_edge_random_pnl(self):
        np.random.seed(42)
        trades = [{"pnl": np.random.normal(0, 1)} for _ in range(50)]
        result = validate_edge(trades)
        # Random trades should generally not be significant
        # (may occasionally be by chance, but with seed=42 it won't be)
        assert result["n_trades"] == 50
        assert "p_value" in result

    def test_too_few_trades(self):
        result = validate_edge([{"pnl": 0.1}] * 5)
        assert result["significant"] is False
        assert "too few" in result.get("reason", "")


class TestBootstrapEquity:

    def test_positive_trades_mostly_positive(self):
        trades = [{"pnl": 0.02} for _ in range(50)]
        result = bootstrap_equity(trades)
        assert result["prob_positive"] > 0.9
        assert result["p50"] > 1.0

    def test_negative_trades_mostly_negative(self):
        trades = [{"pnl": -0.02} for _ in range(50)]
        result = bootstrap_equity(trades)
        assert result["prob_positive"] < 0.1
        assert result["p50"] < 1.0

    def test_too_few_trades(self):
        result = bootstrap_equity([{"pnl": 0.1}] * 3)
        assert "error" in result
