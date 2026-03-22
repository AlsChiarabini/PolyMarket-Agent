"""Tests for Kelly Criterion position sizing."""

import pytest

from src.utils.kelly import compute_kelly_stake


class TestKellyStake:

    def test_positive_edge_returns_nonzero(self):
        # Model says 0.80, market price 0.50 -> clear edge
        stake = compute_kelly_stake(0.80, 0.50, bankroll=100.0)
        assert stake > 0

    def test_negative_edge_returns_zero(self):
        # Model says 0.30, market price 0.60 -> no edge
        stake = compute_kelly_stake(0.30, 0.60, bankroll=100.0)
        assert stake == 0.0

    def test_fair_price_returns_zero(self):
        # Model says exactly market price -> no edge
        stake = compute_kelly_stake(0.50, 0.50, bankroll=100.0)
        assert stake == 0.0

    def test_caps_at_max_stake_pct(self):
        # Very strong edge -> should be capped at 10% of bankroll
        stake = compute_kelly_stake(0.99, 0.10, bankroll=100.0, max_stake_pct=0.10)
        assert stake <= 10.0

    def test_fractional_kelly_reduces_stake(self):
        full = compute_kelly_stake(0.80, 0.50, 100.0, kelly_fraction=1.0, max_stake_pct=1.0)
        quarter = compute_kelly_stake(0.80, 0.50, 100.0, kelly_fraction=0.25, max_stake_pct=1.0)
        assert quarter < full
        assert abs(quarter - full * 0.25) < 0.01

    def test_invalid_price_returns_zero(self):
        assert compute_kelly_stake(0.80, 0.0, 100.0) == 0.0
        assert compute_kelly_stake(0.80, 1.0, 100.0) == 0.0
        assert compute_kelly_stake(0.80, -0.1, 100.0) == 0.0

    def test_invalid_prob_returns_zero(self):
        assert compute_kelly_stake(0.0, 0.50, 100.0) == 0.0
        assert compute_kelly_stake(1.0, 0.50, 100.0) == 0.0

    def test_zero_bankroll_returns_zero(self):
        assert compute_kelly_stake(0.80, 0.50, 0.0) == 0.0

    def test_stake_scales_with_bankroll(self):
        s1 = compute_kelly_stake(0.70, 0.40, bankroll=100.0, max_stake_pct=1.0)
        s2 = compute_kelly_stake(0.70, 0.40, bankroll=200.0, max_stake_pct=1.0)
        assert abs(s2 / s1 - 2.0) < 0.01

    def test_higher_prob_means_higher_stake(self):
        s1 = compute_kelly_stake(0.60, 0.40, 100.0, max_stake_pct=1.0)
        s2 = compute_kelly_stake(0.80, 0.40, 100.0, max_stake_pct=1.0)
        assert s2 > s1
