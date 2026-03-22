# Polymarket Multi-Agent Trading Bot — Build Briefing v2

> **Per Claude Opus**: questo documento descrive un sistema completo da costruire iterativamente.
> L'obiettivo è un bot autonomo multi-agente per Polymarket, con rigore matematico e codice production-ready.
> Leggi tutto prima di scrivere codice. Ogni sezione dipende dalle precedenti.
>
> **v2**: incorpora correzioni critiche su data leakage, model uncertainty, edge sizing,
> slippage, survivorship bias, position management, e validazione statistica dell'edge.

---

## Contesto del Progetto

**Cosa**: un sistema multi-agente che opera autonomamente su [Polymarket](https://polymarket.com) — un mercato predittivo decentralizzato su Polygon dove si scommette YES/NO su eventi reali.

**Perché**: esperimento sociale + portfolio project per colloqui ML/Data Science. L'obiettivo è dimostrare rigore metodologico end-to-end: data pipeline → modello calibrato → backtest onesto → esecuzione live → monitoring. Il target è un **tasso di ritorno positivo statisticamente significativo**, anche di pochi euro.

**Budget**: 50€ live, dopo validazione offline completa.

**Stack disponibile**:
- Python 3.11+
- scikit-learn, XGBoost, pandas, numpy, scipy, shap
- SQLite (poi PostgreSQL se serve)
- Ollama locale (qwen3, qwen2.5-coder) per agenti LLM
- Streamlit per dashboard
- `py-clob-client` per Polymarket API

---

## Architettura Generale

```
┌─────────────────────────────────────────────────────┐
│                  ORCHESTRATOR AGENT                  │
│         coordina il ciclo, logga ogni decisione      │
└──────┬──────────────┬──────────────┬────────────────┘
       │              │              │
       ▼              ▼              ▼
┌──────────┐   ┌───────────┐   ┌────────────┐
│  SCOUT   │   │   QUANT   │   │    RISK    │
│  agent   │   │   agent   │   │   agent    │
└──────────┘   └───────────┘   └────────────┘
       │              │              │
       └──────────────┴──────────────┘
                      │
                      ▼
              ┌──────────────┐
              │   MONITOR    │
              │    agent     │
              └──────────────┘
                      │
                      ▼
              ┌──────────────┐
              │   EXECUTOR   │
              │    agent     │
              └──────────────┘
                      │
                      ▼
              ┌──────────────┐
              │   DATABASE   │
              │  + LOGGER    │
              └──────────────┘
```

Ogni agente è una classe Python autonoma con responsabilità singola. Comunicano via dizionari strutturati (niente accoppiamento implicito).

**Aggiunta v2**: il **Monitor Agent** rivaluta le posizioni aperte e genera segnali di uscita anticipata (take profit / stop loss dinamico / model reversal).

---

## Fase 0 — Data Pipeline

### Obiettivo
Avere dati storici di mercati risolti in locale prima di scrivere un solo agente.

### Fonte dati
Polymarket espone una CLOB API pubblica e una Gamma API per i metadati:

```python
import requests
import time

CLOB_BASE  = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"

def fetch_resolved_markets(limit=100, offset=0):
    """Usa la Gamma API per mercati con metadati completi."""
    return requests.get(
        f"{GAMMA_BASE}/markets",
        params={"closed": True, "limit": limit, "offset": offset}
    ).json()

def fetch_price_history(token_id: str, fidelity: int = 60):
    """Price history oraria per un token specifico (YES o NO)."""
    return requests.get(
        f"{CLOB_BASE}/prices-history",
        params={"market": token_id, "interval": "max", "fidelity": fidelity}
    ).json()

def fetch_open_markets(limit=100, offset=0):
    """Mercati attualmente aperti per lo Scout Agent."""
    return requests.get(
        f"{GAMMA_BASE}/markets",
        params={"active": True, "closed": False, "limit": limit, "offset": offset}
    ).json()
```

### Schema database

```sql
CREATE TABLE markets (
    market_id       TEXT PRIMARY KEY,
    condition_id    TEXT,
    question        TEXT NOT NULL,
    category        TEXT,
    created_at      TIMESTAMP,
    end_date        TIMESTAMP,
    outcome         INTEGER,         -- 1=YES, 0=NO, NULL=non risolto
    resolution_type TEXT DEFAULT 'pending',  -- 'clean_yes','clean_no','ambiguous','voided','pending'
    total_volume    REAL,
    avg_spread      REAL,
    token_id_yes    TEXT,
    token_id_no     TEXT
);

CREATE TABLE price_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id     TEXT REFERENCES markets(market_id),
    timestamp     TIMESTAMP NOT NULL,
    price         REAL NOT NULL,   -- prezzo YES [0,1]
    volume_1h     REAL,
    bid           REAL,
    ask           REAL
);

CREATE TABLE trades (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id     TEXT REFERENCES markets(market_id),
    entered_at    TIMESTAMP,
    exited_at     TIMESTAMP,
    exit_reason   TEXT,            -- 'resolution','take_profit','stop_loss','model_reversal'
    entry_price   REAL,
    exit_price    REAL,
    model_prob    REAL,
    model_std     REAL,            -- incertezza del modello al momento dell'entrata
    stake_eur     REAL,
    pnl_eur       REAL,
    rationale     TEXT
);

CREATE TABLE decisions (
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

CREATE INDEX idx_price_history_market ON price_history(market_id, timestamp);
CREATE INDEX idx_trades_market ON trades(market_id);
CREATE INDEX idx_decisions_timestamp ON decisions(timestamp);
```

**Correzione v2**: aggiunto `resolution_type` per tracciare mercati ambigui/annullati (survivorship bias).
Aggiunta tabella `decisions` separata per il logging completo. Aggiunto `model_std` ovunque.

### Deliverable Fase 0
- [ ] Script di ingestion che scarica e salva tutto in SQLite
- [ ] Almeno 500 mercati risolti con price history completa
- [ ] Mercati voided/ambiguous tracciati separatamente
- [ ] Funzione di validazione che controlla integrità dei dati

---

## Fase 1 — Feature Engineering

### Principio
Ogni feature deve avere una giustificazione economica, non solo statistica.
**Critico**: servono feature **esogene** al prezzo — il prezzo stesso è già l'aggregazione del mercato.

### Feature set completo

```python
import numpy as np
import pandas as pd

def build_features(market_id: str, db, as_of: pd.Timestamp = None) -> dict:
    """
    Costruisce le feature per un mercato.
    as_of: timestamp di riferimento per evitare data leakage nel backtest.
           Se None, usa il momento corrente (live mode).
    """
    if as_of is None:
        as_of = pd.Timestamp.now()

    prices = db.get_price_history(market_id, before=as_of)
    market = db.get_market(market_id)

    if len(prices) < 48:  # minimo 2 giorni di dati
        return None

    p = prices["price"]
    log_ret = np.log(p / p.shift(1)).dropna()

    features = {}

    # === PRICE DYNAMICS ===
    features["price_current"]     = p.iloc[-1]
    features["momentum_24h"]      = _safe_momentum(p, 24)
    features["momentum_7d"]       = _safe_momentum(p, 168)
    features["volatility_14d"]    = log_ret[-336:].std() * np.sqrt(24) if len(log_ret) >= 48 else np.nan

    # Distanza dalla media storica — segnala mean reversion
    features["price_vs_mean_30d"] = p.iloc[-1] - p[-720:].mean()

    # Dove siamo nel range storico? 0=minimo, 1=massimo
    features["price_percentile"]  = (p.iloc[-1] - p.min()) / (p.max() - p.min() + 1e-8)

    # === MICROSTRUCTURA ===
    features["spread"]            = prices["ask"].iloc[-1] - prices["bid"].iloc[-1]
    features["relative_spread"]   = features["spread"] / (p.iloc[-1] + 1e-8)
    features["volume_24h"]        = prices["volume_1h"][-24:].sum()

    # Spike di volume rispetto alla media — segnala informazione nuova
    features["volume_vs_avg"]     = (
        prices["volume_1h"][-24:].mean() / (prices["volume_1h"][-168:].mean() + 1e-8)
    )

    # === TEMPORALI ===
    days_to_exp = (market["end_date"] - as_of).days
    features["days_to_expiry"]    = days_to_exp
    features["time_decay"]        = 1.0 / max(days_to_exp, 1)

    # === CALIBRAZIONE STORICA DI CATEGORIA (leak-free) ===
    # Brier Score calcolato SOLO su mercati risolti PRIMA di as_of
    features["category_brier"]    = db.get_category_brier(market["category"], before=as_of)

    # === CROSS-MARKET SIGNALS (informazione esogena) ===
    # Cerca mercati correlati e calcola la divergenza di prezzo
    features["cross_market_divergence"] = db.get_cross_market_signal(market_id, as_of)

    # === CATEGORY BIAS (informazione esogena) ===
    # Bias storico della categoria: media(outcome - final_price) prima di as_of
    # Positivo = mercato sottostima YES, Negativo = sovrastima YES
    features["category_bias"]     = db.get_category_bias(market["category"], before=as_of)

    # Sostituisci NaN con mediana storica
    return _fill_missing_with_median(features, db)


def _safe_momentum(p: pd.Series, lookback: int) -> float:
    if len(p) < lookback + 1:
        return 0.0
    prev = p.iloc[-lookback]
    if prev == 0:
        return 0.0
    return (p.iloc[-1] - prev) / prev


def _fill_missing_with_median(features: dict, db) -> dict:
    """Se manca un valore, usa la mediana storica. Mai eccezioni."""
    medians = db.get_feature_medians()
    for k, v in features.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            features[k] = medians.get(k, 0.0)
    return features
```

**Correzione v2**:
- Parametro `as_of` per evitare data leakage nel walk-forward backtest.
- `category_brier` calcolato solo su mercati risolti prima del timestamp corrente.
- Aggiunte feature esogene: `cross_market_divergence`, `category_bias`.
- Gestione robusta dei NaN con mediana storica.

### Brier Score per categoria (leak-free)

```python
def compute_category_brier(category: str, db, before: pd.Timestamp) -> float:
    """
    Brier Score = mean((predicted_prob - outcome)^2)
    SOLO su mercati risolti PRIMA di `before` per evitare data leakage.
    """
    markets = db.get_resolved_markets_by_category(category, resolved_before=before)
    scores = []
    for m in markets:
        final_price = db.get_final_price(m["market_id"])  # prezzo 24h prima della risoluzione
        outcome = m["outcome"]
        scores.append((final_price - outcome) ** 2)
    return np.mean(scores) if scores else 0.5
```

---

## Fase 2 — Il Modello

### Architettura: ensemble con incertezza

Il modello è un ensemble RF + XGBoost con:
1. **Calibrazione di Platt** — allinea le probabilità alle frequenze reali
2. **Stima di incertezza** — dal disaccordo tra i sub-modelli
3. **Pesi ottimizzati** — scelti minimizzando il Brier Score sulla validation set

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from scipy.optimize import minimize_scalar
import numpy as np
import hashlib
import json

class PolymarketModel:

    def __init__(self):
        rf_base = RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        self.rf = CalibratedClassifierCV(rf_base, method="sigmoid", cv=5)

        self.xgb = CalibratedClassifierCV(
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42
            ),
            method="sigmoid",
            cv=5
        )

        self.w_rf = 0.5  # inizializzazione — verrà ottimizzato in fit()
        self.version = None
        self.feature_names = None

    def fit(self, X, y, feature_names=None):
        self.rf.fit(X, y)
        self.xgb.fit(X, y)

        # Ottimizza pesi ensemble su training set (via cross-val interno)
        self._optimize_weights(X, y)

        # Versione del modello per tracciabilità
        self.feature_names = feature_names
        self.version = self._compute_version(X, feature_names)

    def _optimize_weights(self, X, y):
        """Trova il peso ottimale RF vs XGBoost minimizzando il Brier Score."""
        p_rf  = self.rf.predict_proba(X)[:, 1]
        p_xgb = self.xgb.predict_proba(X)[:, 1]

        def brier(w):
            p = w * p_rf + (1 - w) * p_xgb
            return np.mean((p - y) ** 2)

        result = minimize_scalar(brier, bounds=(0, 1), method="bounded")
        self.w_rf = result.x

    def predict_with_uncertainty(self, X):
        """
        Restituisce (probabilita_media, incertezza).
        L'incertezza è il semi-disaccordo tra RF e XGBoost.
        """
        p_rf  = self.rf.predict_proba(X)[:, 1]
        p_xgb = self.xgb.predict_proba(X)[:, 1]

        p_mean = self.w_rf * p_rf + (1 - self.w_rf) * p_xgb
        p_std  = np.abs(p_rf - p_xgb) / 2.0

        return p_mean, p_std

    def _compute_version(self, X, feature_names) -> str:
        """Hash per tracciabilità: timestamp + feature list."""
        import datetime
        ts = datetime.datetime.now().isoformat()
        feat_str = json.dumps(feature_names or [], sort_keys=True)
        h = hashlib.md5(feat_str.encode()).hexdigest()[:8]
        return f"{ts}_{h}"
```

**Correzioni v2**:
- XGBoost è **anche calibrato** con Platt Scaling (prima non lo era).
- `predict_with_uncertainty()` restituisce anche la stima di incertezza.
- Pesi ensemble ottimizzati via `minimize_scalar` (prima hardcoded 0.6/0.4).
- Model versioning per tracciabilità.

### Verifica della calibrazione

```python
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

def plot_calibration(y_true, y_prob, save_path="calibration_curve.png"):
    fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
    plt.figure(figsize=(8, 8))
    plt.plot(mean_pred, fraction_pos, "s-", label="Modello")
    plt.plot([0, 1], [0, 1], "k--", label="Perfetta calibrazione")
    plt.xlabel("Probabilita stimata")
    plt.ylabel("Frequenza reale")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150)
    plt.close()
```

---

## Fase 3 — Backtest Rigoroso

### Walk-Forward Validation

**Non usare mai un semplice train/test split su dati temporali.** Walk-forward simula la produzione:

```
Fold 1: |=train=|=test=|
Fold 2:          |=train=|=test=|
Fold 3:                   |=train=|=test=|
```

```python
from sklearn.model_selection import TimeSeriesSplit

def walk_forward_backtest(X, y, market_data, feature_names, model_class, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = model_class()
        model.fit(X_train, y_train, feature_names=feature_names)
        probs, stds = model.predict_with_uncertainty(X_test)

        results = simulate_trading(probs, stds, y_test, market_data[test_idx])
        all_results.append(results)

    return aggregate_results(all_results)
```

### Simulazione realistica con spread e slippage

```python
def estimate_slippage(stake: float, volume_24h: float) -> float:
    """Market impact: sqrt del rapporto stake/volume."""
    return 0.01 * np.sqrt(stake / (volume_24h + 1e-8))

def simulate_trading(probs, stds, outcomes, market_data):
    """
    Entra solo quando:
    1. L'edge supera 2 deviazioni standard dell'incertezza del modello
    2. Kelly conservativo (usa lower bound della probabilita)
    """
    equity = [1.0]
    trades = []

    for prob, std, outcome, market in zip(probs, stds, outcomes, market_data):
        market_price = market["price"]
        spread       = market["spread"]
        volume_24h   = market["volume_24h"]

        # Criterio di entrata basato su incertezza (NON threshold fisso)
        edge = prob - market_price
        if edge <= 2 * std:
            continue  # edge non significativamente diverso da zero

        # Kelly conservativo: usa il lower bound della stima
        conservative_prob = prob - std
        if conservative_prob <= market_price:
            continue  # nemmeno il lower bound giustifica l'entrata

        # Costi realistici
        slippage     = estimate_slippage(
            compute_kelly_stake(conservative_prob, market_price, equity[-1]),
            volume_24h
        )
        actual_entry = market_price + spread / 2 + slippage
        actual_exit  = float(outcome)  # alla risoluzione lo spread e' ~0

        stake = compute_kelly_stake(conservative_prob, actual_entry, bankroll=equity[-1])
        if stake <= 0:
            continue

        pnl = (actual_exit - actual_entry) * stake
        equity.append(equity[-1] + pnl)
        trades.append({
            "prob": prob, "std": std, "conservative_prob": conservative_prob,
            "entry": actual_entry, "outcome": outcome, "pnl": pnl,
            "slippage": slippage,
        })

    return equity, trades
```

**Correzioni v2**:
- Edge threshold basato sull'incertezza del modello (2*std), non su multiplo fisso.
- Kelly usa il **lower bound** della probabilita, non il punto medio.
- Slippage modellato come sqrt(stake/volume).
- Exit alla risoluzione con spread ~0 (corretto — il mercato converge a 0 o 1).

### Metriche complete

```python
def compute_metrics(equity_curve: list, trades: list, risk_free: float = 0.0) -> dict:
    eq = np.array(equity_curve)

    if len(eq) < 2 or len(trades) == 0:
        return {"error": "dati insufficienti"}

    log_ret = np.log(eq[1:] / eq[:-1])

    # Sharpe Ratio annualizzato (252 trading days)
    sharpe = (log_ret.mean() - risk_free) / (log_ret.std() + 1e-8) * np.sqrt(252)

    # Max Drawdown
    rolling_max = np.maximum.accumulate(eq)
    drawdown    = (eq - rolling_max) / rolling_max
    max_dd      = drawdown.min()

    # Calmar Ratio
    ann_return = (eq[-1] / eq[0]) ** (252 / len(eq)) - 1
    calmar     = ann_return / (abs(max_dd) + 1e-8)

    # Win Rate e Profit Factor
    pnls          = [t["pnl"] for t in trades]
    wins          = [p for p in pnls if p > 0]
    losses        = [p for p in pnls if p < 0]
    win_rate      = len(wins) / len(pnls)
    profit_factor = sum(wins) / (abs(sum(losses)) + 1e-8)

    return {
        "sharpe":        round(sharpe, 3),
        "max_drawdown":  round(max_dd, 3),
        "calmar":        round(calmar, 3),
        "win_rate":      round(win_rate, 3),
        "profit_factor": round(profit_factor, 3),
        "total_trades":  len(trades),
        "final_equity":  round(eq[-1], 4),
    }

# Soglie di riferimento:
# Sharpe > 1.0  -> accettabile
# Sharpe > 2.0  -> eccellente
# Profit Factor > 1.5 -> buono
# Max Drawdown < -0.20 -> segnale d'allarme
```

### Validazione statistica dell'edge (NUOVO in v2)

```python
from scipy import stats

def validate_edge(trades: list, confidence: float = 0.95) -> dict:
    """
    Test statistico: il profitto medio e' significativamente diverso da zero?
    Se p_value > 0.05, il profitto non e' distinguibile da fortuna.
    """
    pnls = [t["pnl"] for t in trades]
    if len(pnls) < 10:
        return {"significant": False, "reason": "troppo pochi trade"}

    t_stat, p_value = stats.ttest_1samp(pnls, 0)
    return {
        "t_statistic":  round(t_stat, 3),
        "p_value":      round(p_value, 4),
        "significant":  p_value < (1 - confidence),
        "mean_pnl":     round(np.mean(pnls), 4),
        "std_pnl":      round(np.std(pnls), 4),
        "n_trades":     len(pnls),
    }

def bootstrap_equity(trades: list, n_bootstrap: int = 1000) -> dict:
    """
    Distribuzione dei possibili outcome via bootstrap.
    Mostra il 5th, 50th, 95th percentile dell'equity finale.
    """
    pnls = np.array([t["pnl"] for t in trades])
    final_equities = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(pnls, size=len(pnls), replace=True)
        final_equities.append(1 + np.sum(sample))

    percentiles = np.percentile(final_equities, [5, 50, 95])
    return {
        "p5":  round(percentiles[0], 4),
        "p50": round(percentiles[1], 4),
        "p95": round(percentiles[2], 4),
        "prob_positive": round(np.mean(np.array(final_equities) > 1.0), 3),
    }
```

---

## Fase 4 — Agenti

### Kelly Criterion con incertezza

```
f* = (p * b - q) / b

dove:
  p = probabilita conservativa (model_prob - model_std)
  q = 1 - p
  b = odds netti = (1 / entry_price) - 1
```

Fractional Kelly al 25%, cappato al 10% del bankroll:

```python
def compute_kelly_stake(model_prob: float, entry_price: float, bankroll: float,
                         kelly_fraction: float = 0.25, max_stake_pct: float = 0.10) -> float:
    if entry_price <= 0 or entry_price >= 1:
        return 0.0

    b = (1 / entry_price) - 1
    q = 1 - model_prob
    f_star = (model_prob * b - q) / b

    if f_star <= 0:
        return 0.0

    fractional = f_star * kelly_fraction
    max_stake  = bankroll * max_stake_pct
    return min(fractional * bankroll, max_stake)
```

### Scout Agent

```python
class ScoutAgent:
    """
    Scansiona mercati aperti, restituisce quelli che superano i filtri di liquidita.
    Non sa nulla di probabilita o modelli.
    """

    FILTERS = {
        "min_volume_24h":    1_000,
        "min_days_expiry":   3,
        "max_spread":        0.08,
        "max_price":         0.92,
        "min_price":         0.08,
    }

    def run(self) -> list[dict]:
        markets = self._fetch_open_markets()
        return [m for m in markets if self._passes_filters(m)]

    def _passes_filters(self, market: dict) -> bool:
        f = self.FILTERS
        return (
            market.get("volume_24h", 0)     >= f["min_volume_24h"]   and
            market.get("days_to_expiry", 0) >= f["min_days_expiry"]  and
            market.get("spread", 1)         <= f["max_spread"]       and
            f["min_price"] <= market.get("price", 0.5) <= f["max_price"]
        )
```

### Quant Agent (con incertezza)

```python
class QuantAgent:
    """
    Stima probabilita reale + incertezza. Non decide se entrare.
    """

    def __init__(self, model, feature_builder):
        self.model   = model
        self.builder = feature_builder

    def analyze(self, market: dict, as_of=None) -> dict | None:
        try:
            features = self.builder.build_features(market["market_id"], as_of=as_of)
            if features is None:
                return None

            feature_vec = np.array([list(features.values())])
            model_prob, model_std = self.model.predict_with_uncertainty(feature_vec)
            model_prob = model_prob[0]
            model_std  = model_std[0]

            market_price = market["price"]
            edge         = model_prob - market_price

            return {
                "market":            market,
                "model_prob":        model_prob,
                "model_std":         model_std,
                "conservative_prob": model_prob - model_std,
                "market_price":      market_price,
                "edge":              edge,
                "edge_in_std":       edge / (model_std + 1e-8),  # edge in unita' di incertezza
            }
        except Exception:
            return None
```

### Risk Agent (con edge basato su incertezza)

```python
class RiskAgent:
    """
    Protezione del bankroll. Approva solo se l'edge e' statisticamente significativo.
    """

    def __init__(self, max_exposure_pct=0.70, min_edge_std=2.0):
        self.max_exposure_pct = max_exposure_pct
        self.min_edge_std     = min_edge_std  # edge minimo in unita' di model_std

    def approve(self, signal: dict, portfolio) -> dict | None:
        reasons = []

        # 1. Edge deve superare min_edge_std deviazioni standard
        if signal["edge_in_std"] < self.min_edge_std:
            reasons.append(f"edge {signal['edge_in_std']:.1f} std < {self.min_edge_std} std")

        # 2. Lower bound della probabilita deve essere > market price
        if signal["conservative_prob"] <= signal["market_price"]:
            reasons.append("conservative_prob <= market_price")

        # 3. Esposizione totale
        if portfolio.total_exposure > self.max_exposure_pct * portfolio.capital:
            reasons.append("portafoglio troppo esposto")

        # 4. Concentrazione per categoria
        category = signal["market"].get("category")
        if portfolio.category_exposure(category) > 0.30 * portfolio.capital:
            reasons.append(f"troppa esposizione su categoria '{category}'")

        if reasons:
            return {"approved": False, "reasons": reasons, **signal}

        # Kelly conservativo: usa conservative_prob
        stake = compute_kelly_stake(
            model_prob  = signal["conservative_prob"],
            entry_price = signal["market_price"],
            bankroll    = portfolio.capital,
        )

        return {**signal, "stake_eur": stake, "approved": True, "reasons": []}
```

### Monitor Agent (NUOVO in v2)

```python
class MonitorAgent:
    """
    Rivaluta posizioni aperte e genera segnali di uscita.
    Motivi di uscita:
    - model_reversal: il modello ha cambiato idea (prob scesa significativamente)
    - target_reached: il prezzo ha raggiunto la nostra stima
    - stop_loss: perdita ha superato la soglia
    """

    def __init__(self, quant, reversal_threshold=0.70, profit_target_std=1.0, max_loss_pct=0.50):
        self.quant              = quant
        self.reversal_threshold = reversal_threshold  # exit se prob < entry_prob * threshold
        self.profit_target_std  = profit_target_std   # exit se price > prob - std
        self.max_loss_pct       = max_loss_pct        # exit se perdita > 50% dello stake

    def check_positions(self, portfolio) -> list[dict]:
        exits = []
        for pos in portfolio.open_positions:
            analysis = self.quant.analyze(pos.market)
            if analysis is None:
                continue

            new_prob = analysis["model_prob"]
            new_std  = analysis["model_std"]

            # Model reversal
            if new_prob < pos.entry_prob * self.reversal_threshold:
                exits.append({"position": pos, "action": "EXIT", "reason": "model_reversal",
                              "new_prob": new_prob})
                continue

            # Take profit
            if pos.current_price > new_prob - new_std * self.profit_target_std:
                exits.append({"position": pos, "action": "EXIT", "reason": "target_reached",
                              "new_prob": new_prob})
                continue

            # Stop loss
            unrealized_pnl = (pos.current_price - pos.entry_price) * pos.stake
            if unrealized_pnl < -self.max_loss_pct * pos.stake:
                exits.append({"position": pos, "action": "EXIT", "reason": "stop_loss",
                              "unrealized_pnl": unrealized_pnl})

        return exits
```

### Orchestrator Agent

```python
class OrchestratorAgent:
    """
    Coordina il ciclo, logga ogni decisione con rationale.
    Il log e' la cosa piu' importante per il portfolio project.
    """

    def __init__(self, scout, quant, risk, monitor, executor, db, portfolio, llm_client=None):
        self.scout    = scout
        self.quant    = quant
        self.risk     = risk
        self.monitor  = monitor
        self.executor = executor
        self.db       = db
        self.portfolio = portfolio
        self.llm      = llm_client

    def run_cycle(self):
        # 1. Controlla posizioni aperte
        exits = self.monitor.check_positions(self.portfolio)
        for exit_signal in exits:
            self.executor.exit_position(exit_signal)
            self.db.log_decision({**exit_signal, "type": "EXIT"})

        # 2. Cerca nuove opportunita
        opportunities = self.scout.run()
        signals       = [self.quant.analyze(m) for m in opportunities]
        signals       = [s for s in signals if s is not None]

        for signal in signals:
            decision = self.risk.approve(signal, self.portfolio)
            rationale = self._build_rationale(signal, decision)

            if decision and decision["approved"]:
                self.executor.place(decision)

            self.db.log_decision({
                "market_id":     signal["market"]["market_id"],
                "model_prob":    signal["model_prob"],
                "model_std":     signal["model_std"],
                "market_price":  signal["market_price"],
                "edge":          signal["edge"],
                "approved":      decision["approved"] if decision else False,
                "stake_eur":     decision.get("stake_eur", 0) if decision else 0,
                "rationale":     rationale,
                "model_version": self.quant.model.version,
                "timestamp":     pd.Timestamp.now(),
            })

    def _build_rationale(self, signal, decision) -> str:
        base = (
            f"Mercato: {signal['market']['question']}\n"
            f"Prezzo mercato: {signal['market_price']:.3f} | "
            f"Prob modello: {signal['model_prob']:.3f} +/- {signal['model_std']:.3f} | "
            f"Edge: {signal['edge']:.3f} ({signal['edge_in_std']:.1f} std)\n"
            f"Decisione: {'ACQUISTO' if (decision and decision['approved']) else 'SKIP'}"
        )
        if decision and not decision["approved"]:
            base += f"\nMotivi blocco: {', '.join(decision['reasons'])}"
        if self.llm:
            base += "\n" + self.llm.explain(signal)
        return base
```

### Executor Agent

```python
class ExecutorAgent:
    """
    Unico agente che tocca l'API e i soldi.
    Gestisce sia entrate che uscite anticipate.
    """

    def __init__(self, clob_client, paper_mode=True):
        self.client     = clob_client
        self.paper_mode = paper_mode

    def place(self, order: dict):
        if self.paper_mode:
            return {"status": "paper", "order": order}

        signed_order = self.client.create_order(
            token_id = order["market"]["token_id_yes"],
            side     = "BUY",
            size     = order["stake_eur"],
            price    = order["market_price"],
        )
        return self.client.post_order(signed_order)

    def exit_position(self, exit_signal: dict):
        if self.paper_mode:
            return {"status": "paper_exit", "signal": exit_signal}

        pos = exit_signal["position"]
        signed_order = self.client.create_order(
            token_id = pos.market["token_id_yes"],
            side     = "SELL",
            size     = pos.stake,
            price    = pos.current_price,
        )
        return self.client.post_order(signed_order)
```

---

## Fase 5 — Dashboard (Streamlit)

La dashboard deve mostrare:

```python
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="Polymarket Bot", layout="wide")

# --- Equity Curve ---
trades = db.get_all_trades()
equity = compute_equity_curve(trades)
fig = go.Figure(go.Scatter(y=equity, mode="lines", name="Equity"))
st.plotly_chart(fig, use_container_width=True)

# --- Metriche ---
metrics = compute_metrics(equity, trades)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Sharpe Ratio", metrics["sharpe"])
col2.metric("Win Rate",     f"{metrics['win_rate']*100:.1f}%")
col3.metric("Max Drawdown", f"{metrics['max_drawdown']*100:.1f}%")
col4.metric("Profit Factor", metrics["profit_factor"])

# --- Significativita statistica ---
edge_stats = validate_edge(trades)
bootstrap  = bootstrap_equity(trades)
col5, col6 = st.columns(2)
col5.metric("p-value", edge_stats["p_value"],
            delta="Significativo" if edge_stats["significant"] else "Non significativo")
col6.metric("P(equity > 1)", f"{bootstrap['prob_positive']*100:.0f}%")

# --- Log decisioni ---
decisions = db.get_decisions()
st.dataframe(decisions)

# --- Calibration Curve ---
st.subheader("Calibrazione del modello")
plot_calibration(...)
```

---

## Roadmap

| Settimana | Deliverable | Criteri di successo |
|-----------|-------------|---------------------|
| 1 | Data pipeline + SQLite | >=500 mercati storici con price history |
| 2 | Feature engineering + modello base | Brier Score < 0.20 in-sample |
| 3 | Walk-forward backtest + validazione statistica | Sharpe > 1.0 OOS, p-value < 0.05 |
| 4 | Scout + Quant + Risk + Monitor agent | Ciclo completo in paper mode |
| 5 | Dashboard Streamlit | Metriche live + log decisioni + calibration |
| 6 | Live con 50EUR | Sistema gira autonomamente |
| 7+ | Iterazione modello | Calibration curve sulla diagonale |

---

## Istruzioni per Opus

1. **Inizia dalla Fase 0** — niente modello senza dati puliti.
2. **Costruisci ogni componente come modulo autonomo** — ogni file ha una sola responsabilita.
3. **Scrivi test per ogni funzione critica** — specialmente `compute_kelly_stake`, `compute_metrics`, `validate_edge`.
4. **Non andare live prima di aver visto** Sharpe > 1.0 E p-value < 0.05 nel backtest walk-forward.
5. **Logga tutto** — ogni decisione deve avere un `rationale` leggibile con incertezza.
6. **La calibration curve e' non-negoziabile** — un modello non calibrato e' peggio di niente.
7. **Paper mode prima di toccare i soldi** — almeno 2 settimane di cicli simulati.
8. Se mancano dati per una feature, **restituisci il valore mediano storico**, non lanciare eccezioni.
9. Esponi sempre la versione del modello nel log (timestamp di training + feature list hash).
10. **Il repository deve essere presentabile a un colloquio ML/Data Science** — codice pulito, requirements.txt.
11. **Ogni predizione deve avere incertezza** — mai fidarsi di una probabilita puntuale per il sizing.
12. **L'edge deve essere statisticamente significativo** — t-test + bootstrap prima di andare live.
13. **Data leakage e' il nemico** — `as_of` parameter ovunque, category_brier leak-free.

---

*Fine briefing v2. Inizia dalla Fase 0: data pipeline.*
