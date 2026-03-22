"""Data ingestion from Polymarket Gamma API and CLOB API."""

import json
import logging
import re
import time
from datetime import datetime

import requests

from src.config import (
    CLOB_BASE,
    GAMMA_BASE,
    INGESTION_BATCH_SIZE,
    INGESTION_RATE_LIMIT_SECONDS,
    MIN_MARKETS_REQUIRED,
)
from src.data.database import Database

logger = logging.getLogger(__name__)

# Patterns that indicate noise/unpredictable markets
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

# Minimum market duration in hours to filter out micro-markets
_MIN_DURATION_HOURS = 24


class PolymarketIngestion:
    """Downloads resolved markets and price history from Polymarket APIs."""

    def __init__(self, db: Database):
        self.db = db
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def run(self, target_markets: int = MIN_MARKETS_REQUIRED):
        """Full ingestion: markets + price history."""
        logger.info("Starting ingestion, target=%d markets", target_markets)
        n_markets = self._ingest_via_events(target_markets)
        logger.info("Ingested %d markets, now fetching price history...", n_markets)
        n_prices = self._ingest_price_history()
        logger.info("Ingestion complete: %d markets, %d price histories", n_markets, n_prices)

        report = self.db.validate_integrity()
        logger.info("Validation: %s", report)
        return report

    def _ingest_via_events(self, target: int) -> int:
        """
        Fetch resolved markets via the /events endpoint, sorted by volume desc.
        This gives us high-quality markets (politics, sports, economics)
        instead of noise (5-min crypto bets, esports props).
        """
        offset = 0
        total = 0
        skipped = 0
        events_seen = 0

        while events_seen < target:
            try:
                resp = self.session.get(
                    f"{GAMMA_BASE}/events",
                    params={
                        "closed": True,
                        "limit": INGESTION_BATCH_SIZE,
                        "offset": offset,
                        "order": "volume",
                        "ascending": False,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                events = resp.json()
            except (requests.RequestException, ValueError) as e:
                logger.warning("Failed to fetch events at offset %d: %s", offset, e)
                break

            if not events:
                logger.info("No more events at offset %d", offset)
                break

            for event in events:
                events_seen += 1
                event_title = event.get("title", "")

                # Extract category from event series
                series = event.get("series", [])
                category = series[0].get("slug", "") if series else ""

                markets = event.get("markets", [])
                for m in markets:
                    # Inject category into market data
                    m["_category"] = category
                    m["_event_title"] = event_title

                    parsed = self._parse_market(m)
                    if parsed and parsed["outcome"] is not None:
                        self.db.upsert_market(parsed)
                        total += 1
                    else:
                        skipped += 1

            logger.info(
                "Progress: %d accepted, %d skipped (%d events scanned)",
                total, skipped, events_seen,
            )
            offset += INGESTION_BATCH_SIZE
            time.sleep(INGESTION_RATE_LIMIT_SECONDS)

            if events_seen >= target:
                break

        return total

    def _is_noise_market(self, question: str) -> bool:
        """Check if a market question matches known noise patterns."""
        return any(p.search(question) for p in _NOISE_PATTERNS)

    def _parse_market(self, raw: dict) -> dict | None:
        """Parse a raw Gamma API market into our schema."""
        try:
            market_id = raw.get("id") or raw.get("conditionId")
            if not market_id:
                return None

            question = raw.get("question", "")
            if not question:
                return None

            # Filter out noise markets
            if self._is_noise_market(question):
                return None

            # Filter out markets that are too short-lived
            created = raw.get("createdAt") or raw.get("startDate")
            end_date = raw.get("endDate") or raw.get("closeTime") or raw.get("closedTime")
            if created and end_date:
                try:
                    from dateutil.parser import parse as parse_date
                    c = parse_date(created)
                    e = parse_date(end_date)
                    duration_hours = (e - c).total_seconds() / 3600
                    if duration_hours < _MIN_DURATION_HOURS:
                        return None
                except (ValueError, TypeError):
                    pass

            # ── Determine outcome from outcomePrices ──
            outcome = None
            resolution_type = "pending"

            outcome_prices = raw.get("outcomePrices")
            if outcome_prices:
                try:
                    if isinstance(outcome_prices, str):
                        prices = json.loads(outcome_prices)
                    else:
                        prices = outcome_prices
                    if len(prices) >= 2:
                        p_yes = float(prices[0])
                        p_no = float(prices[1])
                        if p_yes > 0.99:
                            outcome = 1
                            resolution_type = "clean_yes"
                        elif p_no > 0.99:
                            outcome = 0
                            resolution_type = "clean_no"
                        elif p_yes == 0 and p_no == 0:
                            resolution_type = "ambiguous"
                        else:
                            resolution_type = "ambiguous"
                except (json.JSONDecodeError, ValueError, TypeError):
                    resolution_type = "ambiguous"

            # ── Extract token IDs ──
            tokens = raw.get("clobTokenIds")
            token_yes, token_no = None, None
            if tokens:
                try:
                    token_list = json.loads(tokens) if isinstance(tokens, str) else tokens
                    if isinstance(token_list, list) and len(token_list) >= 2:
                        token_yes = str(token_list[0])
                        token_no = str(token_list[1])
                except (json.JSONDecodeError, IndexError, TypeError):
                    pass

            # Category from event series (injected by _ingest_via_events)
            category = raw.get("_category") or raw.get("category") or raw.get("groupSlug")

            return {
                "market_id": str(market_id),
                "condition_id": raw.get("conditionId"),
                "question": question,
                "category": category,
                "created_at": created,
                "end_date": end_date,
                "outcome": outcome,
                "resolution_type": resolution_type,
                "total_volume": _safe_float(raw.get("volume") or raw.get("volumeNum", 0)),
                "avg_spread": _safe_float(raw.get("spread")),
                "token_id_yes": token_yes,
                "token_id_no": token_no,
            }
        except Exception as e:
            logger.debug("Failed to parse market: %s", e)
            return None

    def _ingest_price_history(self) -> int:
        """Fetch price history for all markets that have a YES token ID."""
        markets = self.db.get_all_markets(resolved_only=True, clean_only=True)
        total = len(markets)
        count = 0
        empty = 0

        for i, m in enumerate(markets):
            token_id = m.get("token_id_yes")
            if not token_id:
                continue

            # Skip if we already have data
            existing = self.db.count_price_rows(m["market_id"])
            if existing > 2:
                count += 1
                continue

            # Try daily fidelity first, fall back to hourly
            rows = self._fetch_price_history(token_id, fidelity=1440)
            if not rows:
                rows = self._fetch_price_history(token_id, fidelity=60)

            if rows:
                self.db.insert_price_history(m["market_id"], rows)
                count += 1
            else:
                empty += 1

            if (i + 1) % 50 == 0:
                logger.info("Price history progress: %d/%d fetched, %d empty", count, i + 1, empty)

            time.sleep(INGESTION_RATE_LIMIT_SECONDS)

        return count

    def _fetch_price_history(self, token_id: str, fidelity: int = 1440) -> list[dict]:
        """Fetch price history from CLOB API."""
        try:
            resp = self.session.get(
                f"{CLOB_BASE}/prices-history",
                params={"market": token_id, "interval": "max", "fidelity": fidelity},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as e:
            logger.debug("Failed price history for %s (fidelity=%d): %s", token_id, fidelity, e)
            return []

        if not data or not isinstance(data, dict):
            return []

        history = data.get("history", [])
        if not history:
            return []

        rows = []
        for point in history:
            ts = point.get("t")
            price = _safe_float(point.get("p"))
            if ts is not None and price is not None:
                try:
                    timestamp = datetime.fromtimestamp(ts).isoformat()
                except (OSError, ValueError):
                    continue
                rows.append({
                    "timestamp": timestamp,
                    "price": price,
                    "volume_1h": None,
                    "bid": None,
                    "ask": None,
                })

        return rows


def _safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def run_ingestion(db_path: str = None, target: int = MIN_MARKETS_REQUIRED):
    """Entry point for CLI ingestion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    db = Database(db_path) if db_path else Database()
    ingestion = PolymarketIngestion(db)
    report = ingestion.run(target_markets=target)
    print(f"\n=== Ingestion Report ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


if __name__ == "__main__":
    run_ingestion()
