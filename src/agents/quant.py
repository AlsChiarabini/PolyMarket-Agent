"""Quant Agent: estimates probability with uncertainty and computes edge."""

import logging

import numpy as np

from src.data.features import FEATURE_NAMES, FeatureBuilder
from src.models.model import PolymarketModel

logger = logging.getLogger(__name__)


class QuantAgent:
    """
    Estimates true probability + uncertainty for each market.
    Does not decide whether to enter — only informs the Risk Agent.
    """

    def __init__(self, model: PolymarketModel, feature_builder: FeatureBuilder):
        self.model = model
        self.builder = feature_builder

    def analyze(self, market: dict, as_of=None) -> dict | None:
        """
        Analyze a market and return signal with probability, uncertainty, and edge.
        For live markets without DB history, uses build_features_from_market.
        Returns None if data is insufficient.
        """
        try:
            # Try full feature build (with price history from DB)
            features = self.builder.build_features(market["market_id"], as_of=as_of)

            # Fallback: build from market dict directly (live markets)
            if features is None:
                features = self.builder.build_features_from_market(market)

            if features is None:
                return None

            feature_vec = np.array([[features[f] for f in FEATURE_NAMES]])
            model_prob, model_std = self.model.predict_with_uncertainty(feature_vec)
            model_prob = float(model_prob[0])
            model_std = float(model_std[0])

            market_price = market.get("price", 0.5)
            edge = model_prob - market_price

            signal = {
                "market": market,
                "model_prob": model_prob,
                "model_std": model_std,
                "conservative_prob": model_prob - model_std,
                "market_price": market_price,
                "edge": edge,
                "edge_in_std": edge / (model_std + 1e-8),
                "features": features,
            }

            logger.debug(
                "Quant: %s | prob=%.3f+/-%.3f | price=%.3f | edge=%.3f (%.1f std)",
                market.get("question", "?")[:50],
                model_prob, model_std, market_price, edge, signal["edge_in_std"],
            )

            return signal

        except Exception as e:
            logger.debug("Quant failed for %s: %s", market.get("market_id"), e)
            return None
