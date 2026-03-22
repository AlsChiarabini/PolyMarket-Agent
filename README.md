# Polymarket Agent

Autonomous multi-agent trading bot for [Polymarket](https://polymarket.com) prediction markets. Uses a calibrated ensemble model (Random Forest + Gradient Boosting + Isotonic Regression) to find mispricings, with full risk management and automated paper trading.

## Architecture

```
Scout ──→ Quant ──→ Risk ──→ Executor
  │         │        │         │
  │    model.predict  │    paper / live
  │                   │
  └───── Orchestrator ←── Monitor
                │
            Database
```

**6 agents**, each with a single responsibility:

| Agent | Role |
|-------|------|
| **Scout** | Scans Polymarket for tradeable opportunities via the Gamma API |
| **Quant** | Estimates true probability + uncertainty, computes edge vs market price |
| **Risk** | Approves/rejects trades based on Kelly sizing, portfolio exposure, and edge significance |
| **Monitor** | Watches open positions for exit signals (reversal, profit target, stop loss) |
| **Executor** | Places orders — paper mode (simulation) or live (CLOB API) |
| **Orchestrator** | Coordinates the full cycle: monitor → scout → analyze → approve → execute |

## Model

- **Ensemble**: Random Forest (200 trees) + Gradient Boosting (150 trees), optimized weights
- **Calibration**: Isotonic regression fitted on cross-validated out-of-fold predictions
- **Features** (11): market price, price dynamics (momentum, volatility, trend), volume, category-level calibration stats
- **Edge detection**: Bidirectional — goes long (buy YES) or short (buy NO) based on edge sign
- **Position sizing**: Fractional Kelly criterion (f=0.15, capped at 5% of capital)

### Backtest Results

Walk-forward backtest on 678 resolved markets:

- **Sharpe ratio**: 9.44
- **Win rate**: 76.3%
- **Profit factor**: 2.065
- **Statistical significance**: p = 0.0001

## Setup

```bash
# Clone
git clone https://github.com/<your-username>/Polymarket-Agent.git
cd Polymarket-Agent

# Install dependencies
pip install -r requirements.txt

# Download market data (takes ~30 min)
python main.py ingest --target 1000

# Run backtest to validate model
python main.py backtest
```

## Usage

```bash
# Run one paper trading cycle
python main.py run --capital 50

# Validate paper trades against real outcomes
python main.py validate

# Available commands
python main.py --help
```

### Automated Paper Trading

The bot is designed to run on cron:

```bash
# Paper trading — twice daily
7 9,21 * * * cd /path/to/Polymarket-Agent && python3 main.py run >> logs/paper.log 2>&1

# Validation — weekly
13 10 * * 0 cd /path/to/Polymarket-Agent && python3 main.py validate >> logs/validate.log 2>&1
```

After 4 weeks of paper trading, the validation report includes:
- Win/loss breakdown and ROI
- Statistical significance test (t-test, p-value)
- Go/no-go verdict for live trading

## Project Structure

```
├── main.py                    # CLI entry point
├── src/
│   ├── config.py              # Central configuration
│   ├── validate.py            # Paper trade validation
│   ├── agents/
│   │   ├── scout.py           # Market discovery
│   │   ├── quant.py           # Probability estimation
│   │   ├── risk.py            # Risk management & sizing
│   │   ├── monitor.py         # Position monitoring
│   │   ├── executor.py        # Order execution
│   │   ├── orchestrator.py    # Agent coordination
│   │   └── portfolio.py       # Portfolio state
│   ├── data/
│   │   ├── database.py        # SQLite storage
│   │   ├── ingestion.py       # Gamma/CLOB API data pull
│   │   └── features.py        # Feature engineering
│   ├── models/
│   │   └── model.py           # Ensemble model + calibration
│   └── backtest/
│       └── engine.py          # Walk-forward backtesting
├── data/                      # SQLite DB + saved model
├── logs/                      # Cron job logs
└── output/                    # Calibration & equity plots
```

## Risk Management

- **Kelly fraction**: 0.15 (conservative, avoids over-betting)
- **Max stake**: 5% of capital per trade
- **Max portfolio exposure**: 70%
- **Max category exposure**: 30%
- **Min edge significance**: 2.0 standard deviations
- **Noise filtering**: Regex patterns exclude low-quality markets (sports micro-props, etc.)
- **Price bounds**: Skips markets with price < 0.05 or > 0.95 (no edge)

## License

MIT
