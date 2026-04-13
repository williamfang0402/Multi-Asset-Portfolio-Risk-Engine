"""Stress-testing module: macro shocks applied to SPY/TLT portfolio.

Each scenario expresses an *instantaneous* shock to each asset (in percent
return space) plus an optional volatility multiplier used when re-pricing the
portfolio under a short Monte-Carlo simulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

import config


@dataclass
class Scenario:
    name: str
    description: str
    # Direct return shocks, keyed by ticker (e.g. {"SPY": -0.10, "TLT": -0.05})
    shocks: dict[str, float] = field(default_factory=dict)
    # Multiplier on each asset's historical volatility during MC re-pricing.
    vol_multiplier: float = 1.0


# Canonical scenario library.  Values are deliberate, round numbers that match
# real historical regimes (e.g. 2013 taper tantrum, 2020 COVID shock).
DEFAULT_SCENARIOS: list[Scenario] = [
    Scenario(
        name="Rate Hike +100bps",
        description="Parallel 100bp upward shift in long rates; equity mildly negative.",
        shocks={"SPY": -0.03, "TLT": -0.10},
        vol_multiplier=1.25,
    ),
    Scenario(
        name="Rate Hike +200bps",
        description="Aggressive 200bp hike, bond-heavy drawdown.",
        shocks={"SPY": -0.06, "TLT": -0.18},
        vol_multiplier=1.5,
    ),
    Scenario(
        name="Volatility Spike",
        description="Volatility regime shift (VIX surge) with moderate equity sell-off.",
        shocks={"SPY": -0.15, "TLT": 0.03},
        vol_multiplier=2.0,
    ),
    Scenario(
        name="Stagflation",
        description="Equities down, bonds down simultaneously (1970s-style).",
        shocks={"SPY": -0.08, "TLT": -0.12},
        vol_multiplier=1.75,
    ),
    Scenario(
        name="Flight to Quality",
        description="Equity crash, bond rally (classic risk-off).",
        shocks={"SPY": -0.12, "TLT": 0.07},
        vol_multiplier=1.5,
    ),
]


def apply_instant_shock(
    scenario: Scenario,
    weights: dict | None = None,
    portfolio_value: float = config.PORTFOLIO_VALUE,
) -> dict:
    """Portfolio impact from the scenario's instantaneous shock vector."""
    weights = weights or config.WEIGHTS
    w_sum = sum(weights.values())
    port_return = sum(
        (weights[t] / w_sum) * scenario.shocks.get(t, 0.0) for t in weights
    )
    return {
        "Scenario": scenario.name,
        "Description": scenario.description,
        "Portfolio Return": round(port_return, 4),
        "P&L ($)": round(port_return * portfolio_value, 2),
    }


def stress_monte_carlo(
    scenario: Scenario,
    asset_returns: pd.DataFrame,
    weights: dict | None = None,
    iterations: int = 5_000,
    horizon: int = 10,
    seed: int = config.RANDOM_SEED,
) -> np.ndarray:
    """Simulate `horizon`-day portfolio returns under a stressed regime.

    Combines the instantaneous shock with continued MC noise where volatility
    is scaled by ``scenario.vol_multiplier``.
    """
    weights = weights or config.WEIGHTS
    cols = list(asset_returns.columns)
    w = np.array([weights[c] for c in cols], dtype=float)
    w /= w.sum()

    mu = asset_returns.mean().values
    cov = asset_returns.cov().values * (scenario.vol_multiplier ** 2)
    shock_vec = np.array([scenario.shocks.get(c, 0.0) for c in cols])

    rng = np.random.default_rng(seed)
    noise = rng.multivariate_normal(mu, cov, size=(iterations, horizon)).sum(axis=1)
    stressed_paths = shock_vec + noise  # shape (iterations, n_assets)
    return stressed_paths @ w


def run_stress_suite(
    asset_returns: pd.DataFrame,
    weights: dict | None = None,
    scenarios: list[Scenario] | None = None,
    portfolio_value: float = config.PORTFOLIO_VALUE,
    confidence: float = config.CONFIDENCE_LEVEL,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run every scenario and return a summary plus per-scenario distributions."""
    scenarios = scenarios or DEFAULT_SCENARIOS
    rows = []
    distributions: dict[str, np.ndarray] = {}

    for scen in scenarios:
        instant = apply_instant_shock(scen, weights, portfolio_value)
        paths = stress_monte_carlo(scen, asset_returns, weights)
        distributions[scen.name] = paths
        losses = -paths
        rows.append(
            {
                **instant,
                "Vol Multiplier": scen.vol_multiplier,
                "Stressed VaR (%)": round(np.quantile(losses, confidence) * 100, 3),
                "Stressed ES (%)": round(
                    losses[losses >= np.quantile(losses, confidence)].mean() * 100, 3
                ),
                "Worst 10-day Loss ($)": round(losses.max() * portfolio_value, 2),
            }
        )

    return pd.DataFrame(rows), distributions
