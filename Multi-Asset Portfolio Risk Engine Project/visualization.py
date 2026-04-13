"""Matplotlib/Seaborn visualisations for the risk engine."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import config

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, filename: str) -> str:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_price_history(prices: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    normalised = prices / prices.iloc[0] * 100
    for col in normalised.columns:
        ax.plot(normalised.index, normalised[col], label=col, linewidth=1.5)
    ax.set_title("Normalised Price History (start = 100)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Index")
    ax.legend()
    return _save(fig, "prices.png")


def plot_return_distributions(returns: pd.DataFrame, port_returns: pd.Series) -> str:
    fig, axes = plt.subplots(1, len(returns.columns) + 1, figsize=(14, 4), sharey=True)
    for ax, col in zip(axes, list(returns.columns) + ["portfolio"]):
        series = port_returns if col == "portfolio" else returns[col]
        sns.histplot(series, bins=80, kde=True, ax=ax, color="steelblue")
        ax.set_title(f"{col} daily returns")
        ax.set_xlabel("return")
    return _save(fig, "return_distributions.png")


def plot_correlation(returns: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(5, 4))
    corr = returns.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                vmin=-1, vmax=1, cbar_kws={"shrink": 0.8})
    ax.set_title("Asset Correlation")
    return _save(fig, "correlation.png")


def plot_var_comparison(results: dict, port_returns: pd.Series) -> str:
    """Overlay VaR/ES thresholds on the empirical return distribution."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(port_returns, bins=100, kde=True, ax=ax,
                 color="lightgray", stat="density")

    colors = {"Historical": "tab:blue", "Parametric": "tab:orange",
              "Monte Carlo": "tab:green"}
    for name, res in results.items():
        ax.axvline(-res.var_pct, color=colors[name], linestyle="--",
                   label=f"{name} VaR ({-res.var_pct*100:.2f}%)")
        ax.axvline(-res.es_pct, color=colors[name], linestyle=":",
                   label=f"{name} ES ({-res.es_pct*100:.2f}%)")
    ax.set_title(f"VaR / ES at {int(config.CONFIDENCE_LEVEL*100)}% "
                 f"(horizon = {config.HORIZON_DAYS}d)")
    ax.set_xlabel("Portfolio return")
    ax.legend(fontsize=8, loc="upper left")
    return _save(fig, "var_comparison.png")


def plot_monte_carlo_histogram(mc_returns: np.ndarray, var_pct: float, es_pct: float) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(mc_returns, bins=100, kde=True, ax=ax, color="seagreen")
    ax.axvline(-var_pct, color="red", linestyle="--",
               label=f"VaR ({-var_pct*100:.2f}%)")
    ax.axvline(-es_pct, color="darkred", linestyle=":",
               label=f"ES ({-es_pct*100:.2f}%)")
    ax.set_title(f"Monte Carlo Simulated Portfolio Returns "
                 f"({len(mc_returns):,} paths)")
    ax.set_xlabel("Simulated return")
    ax.legend()
    return _save(fig, "monte_carlo.png")


def plot_stress_results(summary: pd.DataFrame, distributions: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart of instantaneous P&L
    order = summary.sort_values("Portfolio Return")["Scenario"]
    bar_data = summary.set_index("Scenario").loc[order]
    sns.barplot(x=bar_data.index, y=bar_data["Portfolio Return"] * 100,
                ax=axes[0], hue=bar_data.index, palette="rocket", legend=False)
    axes[0].set_title("Instantaneous Portfolio Return by Scenario")
    axes[0].set_ylabel("Return (%)")
    axes[0].tick_params(axis="x", rotation=25)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")

    # Overlaid KDEs of stressed return distributions
    for name, dist in distributions.items():
        sns.kdeplot(dist, ax=axes[1], label=name, linewidth=1.5)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("10-day Stressed Return Distributions")
    axes[1].set_xlabel("Return")
    axes[1].legend(fontsize=8)
    return _save(fig, "stress_results.png")


def plot_rolling_vol(port_returns: pd.Series, window: int = 60) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    rolling = port_returns.rolling(window).std() * np.sqrt(252)
    ax.plot(rolling.index, rolling, color="crimson", linewidth=1.2)
    ax.set_title(f"Rolling {window}-day Annualised Volatility")
    ax.set_ylabel("Volatility")
    return _save(fig, "rolling_volatility.png")
