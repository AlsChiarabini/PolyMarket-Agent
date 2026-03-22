"""SQLite database layer for Polymarket data."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DB_PATH


class Database:
    """Thread-safe SQLite database for markets, prices, trades, and decisions."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS markets (
        market_id       TEXT PRIMARY KEY,
        condition_id    TEXT,
        question        TEXT NOT NULL,
        category        TEXT,
        created_at      TIMESTAMP,
        end_date        TIMESTAMP,
        outcome         INTEGER,
        resolution_type TEXT DEFAULT 'pending',
        total_volume    REAL,
        avg_spread      REAL,
        token_id_yes    TEXT,
        token_id_no     TEXT
    );

    CREATE TABLE IF NOT EXISTS price_history (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        market_id     TEXT REFERENCES markets(market_id),
        timestamp     TIMESTAMP NOT NULL,
        price         REAL NOT NULL,
        volume_1h     REAL,
        bid           REAL,
        ask           REAL
    );

    CREATE TABLE IF NOT EXISTS trades (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        market_id     TEXT REFERENCES markets(market_id),
        entered_at    TIMESTAMP,
        exited_at     TIMESTAMP,
        exit_reason   TEXT,
        entry_price   REAL,
        exit_price    REAL,
        model_prob    REAL,
        model_std     REAL,
        stake_eur     REAL,
        pnl_eur       REAL,
        rationale     TEXT,
        direction     TEXT DEFAULT 'long',
        status        TEXT DEFAULT 'open'
    );

    CREATE TABLE IF NOT EXISTS decisions (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        market_id     TEXT REFERENCES markets(market_id),
        timestamp     TIMESTAMP NOT NULL,
        model_prob    REAL,
        model_std     REAL,
        market_price  REAL,
        edge          REAL,
        approved      BOOLEAN,
        stake_eur     REAL DEFAULT 0,
        rationale     TEXT,
        model_version TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_ph_market_ts ON price_history(market_id, timestamp);
    CREATE INDEX IF NOT EXISTS idx_trades_market ON trades(market_id);
    CREATE INDEX IF NOT EXISTS idx_decisions_ts ON decisions(timestamp);
    CREATE INDEX IF NOT EXISTS idx_markets_category ON markets(category);
    CREATE INDEX IF NOT EXISTS idx_markets_resolution ON markets(resolution_type);
    """

    def __init__(self, db_path: str | Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self):
        with self._conn() as conn:
            conn.executescript(self.SCHEMA)

    # ── Market CRUD ──────────────────────────────────────────────

    def upsert_market(self, market: dict):
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO markets (market_id, condition_id, question, category,
                    created_at, end_date, outcome, resolution_type,
                    total_volume, avg_spread, token_id_yes, token_id_no)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(market_id) DO UPDATE SET
                    outcome=excluded.outcome,
                    resolution_type=excluded.resolution_type,
                    total_volume=excluded.total_volume,
                    avg_spread=excluded.avg_spread
            """, (
                market["market_id"], market.get("condition_id"),
                market["question"], market.get("category"),
                market.get("created_at"), market.get("end_date"),
                market.get("outcome"), market.get("resolution_type", "pending"),
                market.get("total_volume", 0), market.get("avg_spread"),
                market.get("token_id_yes"), market.get("token_id_no"),
            ))

    def get_market(self, market_id: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM markets WHERE market_id = ?", (market_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_all_markets(self, resolved_only: bool = False, clean_only: bool = False) -> list[dict]:
        query = "SELECT * FROM markets WHERE 1=1"
        if resolved_only:
            query += " AND outcome IS NOT NULL"
        if clean_only:
            query += " AND resolution_type IN ('clean_yes', 'clean_no')"
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(query).fetchall()]

    def get_resolved_markets_by_category(
        self, category: str, resolved_before: pd.Timestamp = None
    ) -> list[dict]:
        query = """SELECT * FROM markets
                   WHERE category = ? AND outcome IS NOT NULL
                   AND resolution_type IN ('clean_yes', 'clean_no')"""
        params = [category]
        if resolved_before is not None:
            query += " AND end_date < ?"
            params.append(resolved_before.isoformat())
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def count_markets(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]

    # ── Price History ────────────────────────────────────────────

    def insert_price_history(self, market_id: str, rows: list[dict]):
        if not rows:
            return
        with self._conn() as conn:
            conn.executemany("""
                INSERT OR IGNORE INTO price_history
                    (market_id, timestamp, price, volume_1h, bid, ask)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [
                (market_id, r["timestamp"], r["price"],
                 r.get("volume_1h"), r.get("bid"), r.get("ask"))
                for r in rows
            ])

    def get_price_history(
        self, market_id: str, before: pd.Timestamp = None
    ) -> pd.DataFrame:
        query = "SELECT * FROM price_history WHERE market_id = ?"
        params = [market_id]
        if before is not None:
            query += " AND timestamp < ?"
            params.append(before.isoformat())
        query += " ORDER BY timestamp ASC"
        with self._conn() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def get_final_price(self, market_id: str, hours_before: int = 24) -> float | None:
        """Price 24h before resolution (proxy for market's final prediction)."""
        market = self.get_market(market_id)
        if not market or not market["end_date"]:
            return None
        end = pd.to_datetime(market["end_date"])
        cutoff = end - pd.Timedelta(hours=hours_before)
        with self._conn() as conn:
            row = conn.execute("""
                SELECT price FROM price_history
                WHERE market_id = ? AND timestamp <= ?
                ORDER BY timestamp DESC LIMIT 1
            """, (market_id, cutoff.isoformat())).fetchone()
        return row[0] if row else None

    def count_price_rows(self, market_id: str) -> int:
        with self._conn() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM price_history WHERE market_id = ?",
                (market_id,)
            ).fetchone()[0]

    # ── Category analytics (leak-free) ───────────────────────────

    def get_category_brier(self, category: str, before: pd.Timestamp = None) -> float:
        markets = self.get_resolved_markets_by_category(category, resolved_before=before)
        scores = []
        for m in markets:
            fp = self.get_final_price(m["market_id"])
            if fp is not None and m["outcome"] is not None:
                scores.append((fp - m["outcome"]) ** 2)
        return float(np.mean(scores)) if scores else 0.5

    def get_category_bias(self, category: str, before: pd.Timestamp = None) -> float:
        """Historical bias: mean(outcome - final_price). Positive = market underestimates YES."""
        markets = self.get_resolved_markets_by_category(category, resolved_before=before)
        biases = []
        for m in markets:
            fp = self.get_final_price(m["market_id"])
            if fp is not None and m["outcome"] is not None:
                biases.append(m["outcome"] - fp)
        return float(np.mean(biases)) if biases else 0.0

    def get_cross_market_signal(self, market_id: str, as_of: pd.Timestamp = None) -> float:
        """
        Cross-market divergence: find markets in the same category and compute
        the std of price deviations. High std = markets disagree = potential opportunity.
        """
        market = self.get_market(market_id)
        if not market or not market["category"]:
            return 0.0

        query = """SELECT m.market_id, ph.price
                   FROM markets m
                   JOIN price_history ph ON m.market_id = ph.market_id
                   WHERE m.category = ? AND m.market_id != ?
                   AND m.outcome IS NULL"""
        params = [market["category"], market_id]
        if as_of:
            query += " AND ph.timestamp <= ?"
            params.append(as_of.isoformat())
        query += """
            AND ph.timestamp = (
                SELECT MAX(ph2.timestamp) FROM price_history ph2
                WHERE ph2.market_id = ph.market_id
            )
        """
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        if not rows:
            return 0.0
        prices = [r[1] for r in rows]
        return float(np.std(prices)) if len(prices) > 1 else 0.0

    def get_all_final_prices(self, hours_before: int = 24) -> dict:
        """Batch query: get final price for all resolved markets. Returns {market_id: price}."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT m.market_id, m.end_date, ph.price
                FROM markets m
                JOIN price_history ph ON m.market_id = ph.market_id
                WHERE m.outcome IS NOT NULL
                  AND m.end_date IS NOT NULL
                  AND ph.timestamp = (
                      SELECT MAX(ph2.timestamp)
                      FROM price_history ph2
                      WHERE ph2.market_id = m.market_id
                        AND ph2.timestamp <= datetime(m.end_date, ? || ' hours')
                  )
            """, (str(-hours_before),)).fetchall()
        return {r[0]: r[2] for r in rows}

    def get_feature_medians(self) -> dict:
        """Return median values for all features (computed from resolved markets)."""
        # This is a static fallback — will be populated during feature computation
        return {
            "price_current": 0.5, "momentum_24h": 0.0, "momentum_7d": 0.0,
            "volatility_14d": 0.05, "price_vs_mean_30d": 0.0,
            "price_percentile": 0.5, "spread": 0.02, "relative_spread": 0.04,
            "volume_24h": 5000, "volume_vs_avg": 1.0, "days_to_expiry": 30,
            "time_decay": 0.033, "category_brier": 0.25,
            "cross_market_divergence": 0.1, "category_bias": 0.0,
        }

    # ── Trades ───────────────────────────────────────────────────

    def insert_trade(self, trade: dict) -> int:
        with self._conn() as conn:
            cursor = conn.execute("""
                INSERT INTO trades (market_id, entered_at, exited_at, exit_reason,
                    entry_price, exit_price, model_prob, model_std,
                    stake_eur, pnl_eur, rationale, direction, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade["market_id"], trade.get("entered_at"), trade.get("exited_at"),
                trade.get("exit_reason"), trade.get("entry_price"), trade.get("exit_price"),
                trade.get("model_prob"), trade.get("model_std"),
                trade.get("stake_eur"), trade.get("pnl_eur"), trade.get("rationale"),
                trade.get("direction", "long"), trade.get("status", "open"),
            ))
            return cursor.lastrowid

    def close_trade(self, trade_id: int, exit_price: float, pnl: float, reason: str):
        with self._conn() as conn:
            conn.execute("""
                UPDATE trades
                SET exited_at = ?, exit_price = ?, pnl_eur = ?, exit_reason = ?, status = 'closed'
                WHERE id = ?
            """, (pd.Timestamp.now().isoformat(), exit_price, pnl, reason, trade_id))

    def get_open_trades(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT t.*, m.question, m.category, m.condition_id, m.end_date, "
                "m.token_id_yes, m.token_id_no, m.total_volume "
                "FROM trades t JOIN markets m ON t.market_id = m.market_id "
                "WHERE t.status = 'open' ORDER BY t.entered_at"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all_trades(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query("SELECT * FROM trades ORDER BY entered_at", conn)

    # ── Decisions ────────────────────────────────────────────────

    def log_decision(self, decision: dict):
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO decisions (market_id, timestamp, model_prob, model_std,
                    market_price, edge, approved, stake_eur, rationale, model_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                decision["market_id"], decision.get("timestamp", pd.Timestamp.now().isoformat()),
                decision.get("model_prob"), decision.get("model_std"),
                decision.get("market_price"), decision.get("edge"),
                decision.get("approved"), decision.get("stake_eur", 0),
                decision.get("rationale"), decision.get("model_version"),
            ))

    def get_decisions(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query("SELECT * FROM decisions ORDER BY timestamp", conn)

    # ── Validation ───────────────────────────────────────────────

    def validate_integrity(self) -> dict:
        """Check data integrity and return a report."""
        with self._conn() as conn:
            total_markets = conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
            resolved = conn.execute(
                "SELECT COUNT(*) FROM markets WHERE outcome IS NOT NULL"
            ).fetchone()[0]
            with_prices = conn.execute("""
                SELECT COUNT(DISTINCT market_id) FROM price_history
            """).fetchone()[0]
            orphan_prices = conn.execute("""
                SELECT COUNT(*) FROM price_history
                WHERE market_id NOT IN (SELECT market_id FROM markets)
            """).fetchone()[0]
            total_price_rows = conn.execute(
                "SELECT COUNT(*) FROM price_history"
            ).fetchone()[0]
            categories = conn.execute(
                "SELECT DISTINCT category FROM markets WHERE category IS NOT NULL"
            ).fetchall()

        return {
            "total_markets": total_markets,
            "resolved_markets": resolved,
            "markets_with_prices": with_prices,
            "orphan_price_rows": orphan_prices,
            "total_price_rows": total_price_rows,
            "categories": [r[0] for r in categories],
            "valid": orphan_prices == 0 and with_prices > 0,
        }
