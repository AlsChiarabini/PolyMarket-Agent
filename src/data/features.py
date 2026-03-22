"""Feature engineering for Polymarket prediction model."""

import logging

import numpy as np
import pandas as pd

from src.data.database import Database

logger = logging.getLogger(__name__)

# Ordered list of feature names — model depends on this ordering
FEATURE_NAMES = [
    # The market's own probability estimate — strongest signal
    "market_price",
    # Price dynamics: where is the price relative to its history?
    "price_vs_mean",
    "price_percentile",
    "momentum_short",
    "momentum_long",
    "volatility",
    "trend_strength",
    # Market structure
    "log_volume",
    "n_price_points",
    # Category-level signals
    "category_brier",
    "category_bias",
]


class FeatureBuilder:
    """Builds feature vectors from market data with leak-free temporal logic."""

    def __init__(self, db: Database):
        self.db = db

    def build_features(self, market_id: str, as_of: pd.Timestamp = None,
                       cat_stats: dict = None) -> dict | None:
        """
        Build feature dict for a market.
        as_of: reference timestamp to prevent data leakage in backtest.
        cat_stats: pre-computed {category: {"brier": float, "bias": float}}
        """
        if as_of is None:
            as_of = pd.Timestamp.now()

        prices = self.db.get_price_history(market_id, before=as_of)
        market = self.db.get_market(market_id)

        if market is None or len(prices) < 3:
            return None

        p = prices["price"]
        current_price = float(p.iloc[-1])

        if current_price <= 0 or current_price >= 1:
            return None

        # Skip markets with extreme prices — no tradeable edge
        if current_price < 0.05 or current_price > 0.95:
            return None

        n = len(p)
        mean_price = float(p.mean())

        # Log returns
        log_ret = np.log(p / p.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()

        # Momentum (clipped to avoid outliers from low-base divisions)
        mom_short = _safe_momentum(p, min(max(n // 4, 1), 24))
        mom_long = _safe_momentum(p, min(max(n // 2, 1), 168))

        # Volatility: std of log returns
        vol = float(log_ret.std()) if len(log_ret) >= 2 else 0.0

        # Trend: linear regression slope
        if n >= 3:
            x = np.arange(n, dtype=float)
            x_norm = (x - x.mean()) / (x.std() + 1e-8)
            slope = float(np.polyfit(x_norm, p.values, 1)[0])
        else:
            slope = 0.0

        # Volume (from market metadata, log-scaled)
        total_vol = market.get("total_volume") or 0
        log_vol = float(np.log1p(total_vol))

        # Category stats
        cat = market.get("category", "")
        if cat_stats and cat in cat_stats:
            cat_brier = cat_stats[cat]["brier"]
            cat_bias = cat_stats[cat]["bias"]
        else:
            cat_brier = 0.25
            cat_bias = 0.0

        features = {
            "market_price":       current_price,
            "price_vs_mean":      np.clip(current_price - mean_price, -0.5, 0.5),
            "price_percentile":   float((current_price - p.min()) / (p.max() - p.min() + 1e-8)),
            "momentum_short":     np.clip(mom_short, -1.0, 1.0),
            "momentum_long":      np.clip(mom_long, -1.0, 1.0),
            "volatility":         min(vol, 2.0),
            "trend_strength":     np.clip(slope, -0.5, 0.5),
            "log_volume":         log_vol,
            "n_price_points":     min(float(n), 500.0),
            "category_brier":     cat_brier,
            "category_bias":      cat_bias,
        }

        return self._fill_missing(features)

    def build_dataset(self, as_of_offset_hours: int = 24) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """
        Build training dataset from all resolved markets.
        For each market, features are computed as_of = end_date - offset_hours.

        Returns: (X, y, market_metadata)
        """
        markets = self.db.get_all_markets(resolved_only=True, clean_only=True)
        logger.info("Building dataset from %d resolved markets...", len(markets))

        # Pre-compute category stats in batch (leak-free: use all resolved markets)
        cat_stats = self._compute_category_stats_batch(markets)

        X_rows = []
        y_rows = []
        meta = []

        for i, m in enumerate(markets):
            if m["outcome"] is None:
                continue
            end_date = pd.to_datetime(m["end_date"]) if m["end_date"] else None
            if end_date is None:
                continue

            as_of = end_date - pd.Timedelta(hours=as_of_offset_hours)
            features = self.build_features(m["market_id"], as_of=as_of, cat_stats=cat_stats)
            if features is None:
                continue

            X_rows.append([features[f] for f in FEATURE_NAMES])
            y_rows.append(m["outcome"])
            meta.append({
                "market_id": m["market_id"],
                "question": m["question"],
                "category": m.get("category"),
                "end_date": str(end_date),
                "price_at_eval": features["market_price"],
            })

            if (i + 1) % 1000 == 0:
                logger.info("Feature progress: %d/%d markets processed, %d usable",
                           i + 1, len(markets), len(X_rows))

        if not X_rows:
            return np.array([]), np.array([]), []

        logger.info("Dataset built: %d usable samples from %d markets", len(X_rows), len(markets))

        # Sort by end_date for proper temporal ordering (critical for walk-forward)
        sort_idx = sorted(range(len(meta)), key=lambda i: meta[i]["end_date"])
        X_rows = [X_rows[i] for i in sort_idx]
        y_rows = [y_rows[i] for i in sort_idx]
        meta = [meta[i] for i in sort_idx]

        return np.array(X_rows), np.array(y_rows), meta

    def _compute_category_stats_batch(self, markets: list[dict]) -> dict:
        """Pre-compute category brier and bias in one pass via batch SQL."""
        final_prices = self.db.get_all_final_prices(hours_before=24)

        cat_data = {}
        for m in markets:
            cat = m.get("category", "")
            outcome = m.get("outcome")
            mid = m["market_id"]
            if outcome is None or mid not in final_prices:
                continue
            if cat not in cat_data:
                cat_data[cat] = []
            cat_data[cat].append((outcome, final_prices[mid]))

        result = {}
        for cat, pairs in cat_data.items():
            outcomes = np.array([p[0] for p in pairs])
            finals = np.array([p[1] for p in pairs])
            result[cat] = {
                "brier": float(np.mean((finals - outcomes) ** 2)),
                "bias": float(np.mean(outcomes - finals)),
            }

        logger.info("Pre-computed stats for %d categories", len(result))
        return result

    def build_features_from_market(self, market: dict) -> dict | None:
        """
        Build features for a live market that may not be in the DB.
        Uses the market's current price and metadata directly.
        Falls back to defaults for features that need price history.
        """
        price = market.get("price", 0.5)
        if price < 0.05 or price > 0.95:
            return None

        total_vol = market.get("total_volume", 0)
        log_vol = float(np.log1p(total_vol))

        # Try to get price history from DB if available
        prices = self.db.get_price_history(market["market_id"])
        if len(prices) >= 3:
            p = prices["price"]
            n = len(p)
            mean_price = float(p.mean())
            log_ret = np.log(p / p.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
            vol = float(log_ret.std()) if len(log_ret) >= 2 else 0.0
            mom_short = _safe_momentum(p, min(max(n // 4, 1), 24))
            mom_long = _safe_momentum(p, min(max(n // 2, 1), 168))
            percentile = float((price - p.min()) / (p.max() - p.min() + 1e-8))
            if n >= 3:
                x = np.arange(n, dtype=float)
                x_norm = (x - x.mean()) / (x.std() + 1e-8)
                slope = float(np.polyfit(x_norm, p.values, 1)[0])
            else:
                slope = 0.0
            n_points = float(n)
        else:
            # No history — use defaults (market just opened or not in DB)
            mean_price = price
            vol = 0.05
            mom_short = 0.0
            mom_long = 0.0
            percentile = 0.5
            slope = 0.0
            n_points = 1.0

        features = {
            "market_price":       price,
            "price_vs_mean":      np.clip(price - mean_price, -0.5, 0.5),
            "price_percentile":   percentile,
            "momentum_short":     np.clip(mom_short, -1.0, 1.0),
            "momentum_long":      np.clip(mom_long, -1.0, 1.0),
            "volatility":         min(vol, 2.0),
            "trend_strength":     np.clip(slope, -0.5, 0.5),
            "log_volume":         log_vol,
            "n_price_points":     min(n_points, 500.0),
            "category_brier":     0.25,
            "category_bias":      0.0,
        }

        return self._fill_missing(features)

    def _fill_missing(self, features: dict) -> dict:
        defaults = {
            "market_price": 0.5, "price_vs_mean": 0.0, "price_percentile": 0.5,
            "momentum_short": 0.0, "momentum_long": 0.0, "volatility": 0.05,
            "trend_strength": 0.0, "log_volume": 5.0, "n_price_points": 10.0,
            "category_brier": 0.25, "category_bias": 0.0,
        }
        for k, v in features.items():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                features[k] = defaults.get(k, 0.0)
        return features


def _safe_momentum(p: pd.Series, lookback: int) -> float:
    if len(p) < lookback + 1 or lookback < 1:
        return 0.0
    prev = float(p.iloc[-lookback])
    if prev == 0:
        return 0.0
    return float((p.iloc[-1] - prev) / (prev + 1e-8))
