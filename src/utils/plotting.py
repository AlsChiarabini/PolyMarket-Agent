"""Plotting utilities for calibration and equity curves."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve


def plot_calibration(y_true, y_prob, save_path: str = "calibration_curve.png"):
    """Plot reliability diagram (calibration curve)."""
    fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(mean_pred, fraction_pos, "s-", color="#2196F3", label="Model", markersize=8)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlabel("Predicted probability", fontsize=12)
    ax.set_ylabel("Observed frequency", fontsize=12)
    ax.set_title("Calibration Curve", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_equity_curve(equity: list, save_path: str = "equity_curve.png"):
    """Plot equity curve with drawdown shading."""
    eq = np.array(equity)
    rolling_max = np.maximum.accumulate(eq)
    drawdown = (eq - rolling_max) / (rolling_max + 1e-8)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[3, 1], sharex=True)

    ax1.plot(eq, color="#2196F3", linewidth=1.5)
    ax1.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    ax1.set_ylabel("Equity", fontsize=12)
    ax1.set_title("Equity Curve", fontsize=14)
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(range(len(drawdown)), drawdown, 0, color="#F44336", alpha=0.3)
    ax2.set_ylabel("Drawdown", fontsize=12)
    ax2.set_xlabel("Trade #", fontsize=12)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bootstrap_distribution(bootstrap_equities: np.ndarray, save_path: str = "bootstrap.png"):
    """Plot histogram of bootstrapped final equities."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(bootstrap_equities, bins=50, color="#2196F3", alpha=0.7, edgecolor="white")
    ax.axvline(x=1.0, color="red", linestyle="--", linewidth=2, label="Break-even")
    ax.axvline(x=np.median(bootstrap_equities), color="green", linestyle="-",
               linewidth=2, label=f"Median: {np.median(bootstrap_equities):.3f}")
    ax.set_xlabel("Final Equity", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Bootstrap Distribution of Final Equity", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
