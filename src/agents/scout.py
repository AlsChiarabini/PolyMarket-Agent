"""Scout Agent: scans open markets and filters by liquidity criteria."""

import json
import logging
import re
import time

import requests

from src.config import GAMMA_BASE, INGESTION_RATE_LIMIT_SECONDS, SCOUT_FILTERS

logger = logging.getLogger(__name__)

# Same noise patterns as ingestion — keep in sync
_NOISE_PATTERNS = [
    re.compile(r"Up or Down", re.IGNORECASE),
    re.compile(r"Odd/Even Total", re.IGNORECASE),
    re.compile(r"First Blood", re.IGNORECASE),
    re.compile(r"Any Player Rampage", re.IGNORECASE),
    re.compile(r"Any Player Ultra Kill", re.IGNORECASE),
    re.compile(r"Ends in Daytime", re.IGNORECASE),
    re.compile(r"Both Teams Beat Roshan", re.IGNORECASE),
    re.compile(r"Both Teams Destroy Barracks", re.IGNORECASE),
]


class ScoutAgent:
    """
    Scans open markets via the /events endpoint (sorted by volume)
    and returns those passing liquidity and quality filters.
    """

    def __init__(self, filters: dict = None, max_events: int = 50):
        self.filters = filters or SCOUT_FILTERS
        self.max_events = max_events
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def run(self) -> list[dict]:
        """Fetch open markets and filter them."""
        markets = self._fetch_open_markets()
        filtered = [m for m in markets if self._passes_filters(m)]
        logger.info("Scout: %d markets fetched, %d passed filters", len(markets), len(filtered))
        return filtered

    def _fetch_open_markets(self) -> list[dict]:
        """Fetch open markets via /events endpoint, sorted by volume."""
        all_markets = []
        offset = 0
        limit = 50

        while offset < self.max_events:
            try:
                resp = self.session.get(
                    f"{GAMMA_BASE}/events",
                    params={
                        "active": True,
                        "closed": False,
                        "limit": limit,
                        "offset": offset,
                        "order": "volume",
                        "ascending": False,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                events = resp.json()
            except (requests.RequestException, ValueError) as e:
                logger.warning("Scout fetch failed at offset %d: %s", offset, e)
                break

            if not events:
                break

            for event in events:
                # Extract category from event series
                series = event.get("series", [])
                category = series[0].get("slug", "") if series else ""
                event_title = event.get("title", "")

                for raw in event.get("markets", []):
                    raw["_category"] = category
                    raw["_event_title"] = event_title
                    parsed = self._parse_market(raw)
                    if parsed:
                        all_markets.append(parsed)

            offset += limit
            if len(events) < limit:
                break
            time.sleep(INGESTION_RATE_LIMIT_SECONDS)

        return all_markets

    def _parse_market(self, raw: dict) -> dict | None:
        """Parse raw Gamma API market into standardized dict."""
        try:
            market_id = raw.get("id") or raw.get("conditionId")
            if not market_id:
                return None

            question = raw.get("question", "")
            if not question:
                return None

            # Filter noise markets
            if any(p.search(question) for p in _NOISE_PATTERNS):
                return None

            # Extract price from outcomePrices
            price = 0.5
            outcome_prices = raw.get("outcomePrices")
            if outcome_prices:
                try:
                    prices = json.loads(outcome_prices) if isinstance(outcome_prices, str) else outcome_prices
                    if prices and len(prices) > 0:
                        price = float(prices[0])
                except (json.JSONDecodeError, ValueError, IndexError):
                    pass

            # Extract tokens
            tokens = raw.get("clobTokenIds")
            token_yes, token_no = None, None
            if tokens:
                try:
                    token_list = json.loads(tokens) if isinstance(tokens, str) else tokens
                    if len(token_list) >= 2:
                        token_yes = str(token_list[0])
                        token_no = str(token_list[1])
                except (json.JSONDecodeError, IndexError):
                    pass

            # Days to expiry
            end_date = raw.get("endDate") or raw.get("closeTime")
            days_to_expiry = 30
            if end_date:
                from datetime import datetime
                try:
                    end_dt = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
                    days_to_expiry = max((end_dt - datetime.now(end_dt.tzinfo)).days, 0)
                except (ValueError, TypeError):
                    pass

            spread = float(raw.get("spread", 0.05) or 0.05)
            volume = float(raw.get("volume24hr", 0) or raw.get("volumeNum", 0) or 0)
            total_volume = float(raw.get("volume", 0) or raw.get("volumeNum", 0) or 0)

            # Category from event (injected by _fetch_open_markets)
            category = raw.get("_category") or raw.get("category") or ""

            return {
                "market_id": str(market_id),
                "condition_id": raw.get("conditionId"),
                "question": question,
                "category": category,
                "end_date": end_date,
                "price": price,
                "spread": spread,
                "volume_24h": volume,
                "days_to_expiry": days_to_expiry,
                "token_id_yes": token_yes,
                "token_id_no": token_no,
                "total_volume": total_volume,
            }
        except Exception as e:
            logger.debug("Failed to parse market: %s", e)
            return None

    def _passes_filters(self, market: dict) -> bool:
        f = self.filters
        return (
            market.get("volume_24h", 0) >= f["min_volume_24h"]
            and market.get("days_to_expiry", 0) >= f["min_days_expiry"]
            and market.get("spread", 1) <= f["max_spread"]
            and f["min_price"] <= market.get("price", 0.5) <= f["max_price"]
        )
