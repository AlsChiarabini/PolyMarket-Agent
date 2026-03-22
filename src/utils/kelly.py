"""Kelly Criterion position sizing."""

from src.config import KELLY_FRACTION, MAX_STAKE_PCT


def compute_kelly_stake(
    model_prob: float,
    entry_price: float,
    bankroll: float,
    kelly_fraction: float = KELLY_FRACTION,
    max_stake_pct: float = MAX_STAKE_PCT,
) -> float:
    """
    Fractional Kelly stake.

    f* = (p * b - q) / b
    where p = model_prob, q = 1-p, b = (1/entry_price) - 1

    Uses fractional Kelly (default 25%) and caps at max_stake_pct of bankroll.
    The caller should pass conservative_prob (model_prob - model_std) as model_prob
    to account for estimation uncertainty.
    """
    if entry_price <= 0 or entry_price >= 1 or bankroll <= 0:
        return 0.0

    if model_prob <= 0 or model_prob >= 1:
        return 0.0

    b = (1.0 / entry_price) - 1.0  # net odds
    q = 1.0 - model_prob
    f_star = (model_prob * b - q) / b

    if f_star <= 0:
        return 0.0  # negative edge, don't enter

    fractional = f_star * kelly_fraction
    max_stake = bankroll * max_stake_pct

    return min(fractional * bankroll, max_stake)
