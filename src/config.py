"""Central configuration for the Polymarket trading bot."""

import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "polymarket.db"

# API endpoints
CLOB_BASE = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"

# Ingestion
INGESTION_BATCH_SIZE = 100
INGESTION_RATE_LIMIT_SECONDS = 0.5
MIN_MARKETS_REQUIRED = 500

# Model
KELLY_FRACTION = 0.15
MAX_STAKE_PCT = 0.05
MIN_EDGE_STD = 2.0

# Risk
MAX_EXPOSURE_PCT = 0.70
MAX_CATEGORY_EXPOSURE_PCT = 0.30

# Scout filters
SCOUT_FILTERS = {
    "min_volume_24h": 1_000,
    "min_days_expiry": 3,
    "max_spread": 0.08,
    "max_price": 0.92,
    "min_price": 0.08,
}

# Monitor
MONITOR_REVERSAL_THRESHOLD = 0.70
MONITOR_PROFIT_TARGET_STD = 1.0
MONITOR_MAX_LOSS_PCT = 0.50

# Paper mode
PAPER_MODE = True
INITIAL_CAPITAL = 50.0
