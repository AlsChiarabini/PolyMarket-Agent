"""
Polymarket Multi-Agent Trading Bot — Main Entry Point.

Usage:
    python main.py ingest          # Phase 0: download data
    python main.py backtest        # Phase 3: run walk-forward backtest
    python main.py run             # Phase 4: run one trading cycle (paper mode)
    python main.py validate        # Phase 5: validate paper trades against outcomes
    python main.py dashboard       # Phase 6: launch Streamlit dashboard
"""

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def cmd_ingest(args):
    """Phase 0: Data ingestion."""
    from src.data.ingestion import run_ingestion
    run_ingestion(target=args.target)


def cmd_backtest(args):
    """Phase 3: Walk-forward backtest."""
    from src.backtest.engine import walk_forward_backtest
    from src.data.database import Database
    from src.data.features import FEATURE_NAMES, FeatureBuilder
    from src.utils.plotting import plot_calibration, plot_equity_curve

    db = Database()
    builder = FeatureBuilder(db)

    logger.info("Building dataset...")
    X, y, meta = builder.build_dataset(as_of_offset_hours=args.offset_hours)

    if len(X) < 50:
        logger.error("Not enough data: %d samples (need >= 50). Run 'python main.py ingest' first.", len(X))
        sys.exit(1)

    logger.info("Dataset: %d samples, %d features", X.shape[0], X.shape[1])
    logger.info("Class balance: %.1f%% YES", y.mean() * 100)

    result = walk_forward_backtest(X, y, meta, n_splits=args.folds)

    # Print results
    print("\n" + "=" * 60)
    print("WALK-FORWARD BACKTEST RESULTS")
    print("=" * 60)

    print("\n--- Metrics ---")
    for k, v in result["metrics"].items():
        print(f"  {k:20s}: {v}")

    print("\n--- Edge Validation ---")
    for k, v in result["edge_validation"].items():
        print(f"  {k:20s}: {v}")

    print("\n--- Bootstrap (equity distribution) ---")
    for k, v in result["bootstrap"].items():
        print(f"  {k:20s}: {v}")

    print("\n--- Per-Fold Brier Scores ---")
    for i, fm in enumerate(result["fold_metrics"]):
        print(f"  Fold {i}: brier={fm['brier_score']}, cal_error={fm.get('calibration_error', 'N/A')}")

    # Train final model on all data and save
    try:
        from src.models.model import PolymarketModel
        model = PolymarketModel()
        model.fit(X, y, feature_names=FEATURE_NAMES)
        model.save("data/model.pkl")
        logger.info("Model saved to data/model.pkl")
        probs = model.predict_proba(X)
        plot_calibration(y, probs, save_path="output/calibration_curve.png")
        plot_equity_curve(result["equity_curve"], save_path="output/equity_curve.png")
        logger.info("Plots saved to output/")
    except Exception as e:
        logger.warning("Could not generate plots/save model: %s", e)

    # Go/No-Go check
    print("\n--- GO/NO-GO ---")
    m = result["metrics"]
    ev = result["edge_validation"]
    go = True

    if m.get("sharpe", 0) < 1.0:
        print("  ✗ Sharpe < 1.0")
        go = False
    else:
        print(f"  ✓ Sharpe = {m['sharpe']}")

    if not ev.get("significant", False):
        print(f"  ✗ Edge not significant (p={ev.get('p_value', 'N/A')})")
        go = False
    else:
        print(f"  ✓ Edge significant (p={ev['p_value']})")

    bs = result["bootstrap"]
    if bs.get("prob_positive", 0) < 0.70:
        print(f"  ✗ P(positive) = {bs.get('prob_positive', 0):.1%} < 70%")
        go = False
    else:
        print(f"  ✓ P(positive) = {bs['prob_positive']:.1%}")

    print(f"\n  {'>>> GO — ready for paper trading' if go else '>>> NO-GO — iterate on model'}")


def cmd_run(args):
    """Phase 4: Run one trading cycle."""
    from src.agents.executor import ExecutorAgent
    from src.agents.monitor import MonitorAgent
    from src.agents.orchestrator import OrchestratorAgent
    from src.agents.portfolio import Portfolio
    from src.agents.quant import QuantAgent
    from src.agents.risk import RiskAgent
    from src.agents.scout import ScoutAgent
    from src.data.database import Database
    from src.data.features import FeatureBuilder
    from src.models.model import PolymarketModel

    db = Database()

    # Load or train model
    model_path = "data/model.pkl"
    try:
        model = PolymarketModel.load(model_path)
        logger.info("Loaded model %s", model.version)
    except FileNotFoundError:
        logger.info("No saved model found. Training from data...")
        from src.data.features import FEATURE_NAMES
        builder = FeatureBuilder(db)
        X, y, _ = builder.build_dataset()
        if len(X) < 50:
            logger.error("Not enough training data. Run 'python main.py ingest' first.")
            sys.exit(1)
        model = PolymarketModel()
        model.fit(X, y, feature_names=FEATURE_NAMES)
        model.save(model_path)

    builder = FeatureBuilder(db)
    portfolio = Portfolio(initial_capital=args.capital)

    # Restore open positions from previous runs
    open_trades = db.get_open_trades()
    if open_trades:
        portfolio.load_from_db(open_trades)
        logger.info("Restored %d open positions (capital=%.2f)", len(open_trades), portfolio.capital)

    scout = ScoutAgent()
    quant = QuantAgent(model, builder)
    risk = RiskAgent()
    monitor = MonitorAgent(quant)
    executor = ExecutorAgent(db, portfolio, paper_mode=True)
    orchestrator = OrchestratorAgent(scout, quant, risk, monitor, executor, db, portfolio)

    logger.info("Running trading cycle (paper mode)...")
    result = orchestrator.run_cycle()

    print("\n--- Cycle Result ---")
    for k, v in result.items():
        print(f"  {k}: {v}")


def cmd_validate(args):
    """Phase 5: Validate paper trades against real outcomes."""
    from src.validate import run_validation
    run_validation()


def cmd_dashboard(args):
    """Phase 6: Launch Streamlit dashboard."""
    import subprocess
    subprocess.run(["streamlit", "run", "dashboard/app.py"], check=True)


def main():
    parser = argparse.ArgumentParser(description="Polymarket Trading Bot")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Download market data")
    p_ingest.add_argument("--target", type=int, default=500, help="Target number of events to scan")

    # backtest
    p_bt = subparsers.add_parser("backtest", help="Run walk-forward backtest")
    p_bt.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    p_bt.add_argument("--offset-hours", type=int, default=24, help="Hours before resolution for feature eval")

    # run
    p_run = subparsers.add_parser("run", help="Run one trading cycle")
    p_run.add_argument("--capital", type=float, default=50.0, help="Initial capital in EUR")

    # validate
    subparsers.add_parser("validate", help="Validate paper trades against real outcomes")

    # dashboard
    subparsers.add_parser("dashboard", help="Launch Streamlit dashboard")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "validate":
        cmd_validate(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
