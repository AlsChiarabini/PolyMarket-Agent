"""Tests for portfolio management."""

import pytest

from src.agents.portfolio import Portfolio


class TestPortfolio:

    def test_initial_state(self):
        p = Portfolio(initial_capital=100.0)
        assert p.capital == 100.0
        assert p.total_exposure == 0
        assert p.total_equity == 100.0
        assert len(p.open_positions) == 0

    def test_open_position_reduces_capital(self):
        p = Portfolio(100.0)
        p.open_position({
            "market": {"market_id": "test", "category": "politics"},
            "market_price": 0.50,
            "model_prob": 0.70,
            "model_std": 0.05,
            "stake_eur": 10.0,
        })
        assert p.capital == 90.0
        assert p.total_exposure == 10.0
        assert len(p.open_positions) == 1

    def test_close_position_restores_capital(self):
        p = Portfolio(100.0)
        p.open_position({
            "market": {"market_id": "test", "category": "politics"},
            "market_price": 0.50,
            "model_prob": 0.70,
            "model_std": 0.05,
            "stake_eur": 10.0,
        })
        closed = p.close_position("test", exit_price=0.80, reason="resolution")
        assert closed is not None
        assert closed["pnl"] == (0.80 - 0.50) * 10.0
        assert p.capital == 100.0 + closed["pnl"]
        assert len(p.open_positions) == 0

    def test_category_exposure(self):
        p = Portfolio(100.0)
        for i in range(3):
            p.open_position({
                "market": {"market_id": f"test_{i}", "category": "sports"},
                "market_price": 0.50,
                "model_prob": 0.70,
                "model_std": 0.05,
                "stake_eur": 5.0,
            })
        assert p.category_exposure("sports") == 15.0
        assert p.category_exposure("politics") == 0.0

    def test_close_nonexistent_returns_none(self):
        p = Portfolio(100.0)
        assert p.close_position("nonexistent", 0.5, "test") is None
