"""Streamlit dashboard for the Polymarket trading bot."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtest.engine import bootstrap_equity, compute_metrics, validate_edge
from src.data.database import Database

st.set_page_config(page_title="Polymarket Bot", layout="wide", page_icon="📊")

# ── Database connection ──
@st.cache_resource
def get_db():
    return Database()

db = get_db()


# ── Header ──
st.title("Polymarket Multi-Agent Trading Bot")

# ── Portfolio Summary ──
st.header("Portfolio")
trades_df = db.get_all_trades()

if trades_df.empty:
    st.warning("No trades yet. Run the bot first to see results.")
    st.stop()

# Compute equity curve from trades
completed_trades = trades_df[trades_df["pnl_eur"].notna()].to_dict("records")

if not completed_trades:
    st.warning("No completed trades yet.")
    st.stop()

equity = [50.0]  # initial capital
for t in completed_trades:
    equity.append(equity[-1] + (t.get("pnl_eur") or 0))

metrics = compute_metrics(equity, completed_trades)

# ── KPI Row ──
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Final Equity", f"€{metrics.get('final_equity', 0) * 50:.2f}")
col2.metric("Return", f"{metrics.get('return_pct', 0):.1f}%")
col3.metric("Sharpe Ratio", metrics.get("sharpe", "N/A"))
col4.metric("Win Rate", f"{metrics.get('win_rate', 0) * 100:.1f}%")
col5.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0) * 100:.1f}%")
col6.metric("Profit Factor", metrics.get("profit_factor", "N/A"))

# ── Statistical Significance ──
st.header("Statistical Validation")
col_stat1, col_stat2 = st.columns(2)

edge_stats = validate_edge(completed_trades)
with col_stat1:
    if "error" not in edge_stats:
        st.metric("p-value (t-test)", f"{edge_stats['p_value']:.4f}",
                  delta="Significant ✓" if edge_stats["significant"] else "Not significant")
        st.metric("Mean PnL", f"€{edge_stats['mean_pnl']:.4f}")
        st.metric("95% CI", f"[{edge_stats['confidence_interval_95'][0]:.4f}, "
                  f"{edge_stats['confidence_interval_95'][1]:.4f}]")
    else:
        st.warning(edge_stats.get("reason", "Insufficient data"))

bootstrap = bootstrap_equity(completed_trades)
with col_stat2:
    if "error" not in bootstrap:
        st.metric("P(positive return)", f"{bootstrap['prob_positive'] * 100:.0f}%")
        st.metric("Median equity", f"{bootstrap['p50']:.4f}")
        st.metric("5th-95th percentile", f"[{bootstrap['p5']:.3f}, {bootstrap['p95']:.3f}]")
    else:
        st.warning(bootstrap.get("error", "Insufficient data"))

# ── Equity Curve ──
st.header("Equity Curve")
fig_equity = go.Figure()
fig_equity.add_trace(go.Scatter(
    y=equity, mode="lines", name="Equity",
    line=dict(color="#2196F3", width=2),
))
fig_equity.add_hline(y=equity[0], line_dash="dash", line_color="gray",
                      annotation_text="Initial")
fig_equity.update_layout(
    yaxis_title="Equity",
    xaxis_title="Trade #",
    template="plotly_white",
    height=400,
)
st.plotly_chart(fig_equity, use_container_width=True)

# ── Drawdown ──
eq_arr = np.array(equity)
rolling_max = np.maximum.accumulate(eq_arr)
drawdown = (eq_arr - rolling_max) / (rolling_max + 1e-8) * 100

fig_dd = go.Figure()
fig_dd.add_trace(go.Scatter(
    y=drawdown, mode="lines", fill="tozeroy",
    name="Drawdown %", line=dict(color="#F44336"),
))
fig_dd.update_layout(
    yaxis_title="Drawdown %",
    xaxis_title="Trade #",
    template="plotly_white",
    height=250,
)
st.plotly_chart(fig_dd, use_container_width=True)

# ── Decision Log ──
st.header("Decision Log")
decisions_df = db.get_decisions()
if not decisions_df.empty:
    display_cols = [c for c in ["timestamp", "market_id", "model_prob", "model_std",
                                 "market_price", "edge", "approved", "stake_eur",
                                 "rationale", "model_version"]
                    if c in decisions_df.columns]
    st.dataframe(decisions_df[display_cols], use_container_width=True, height=400)
else:
    st.info("No decisions logged yet.")

# ── Trades Table ──
st.header("Trade History")
st.dataframe(trades_df, use_container_width=True, height=400)

# ── Data Integrity ──
with st.expander("Data Integrity Report"):
    report = db.validate_integrity()
    for k, v in report.items():
        st.text(f"{k}: {v}")
