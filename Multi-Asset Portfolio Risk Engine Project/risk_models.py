"""VaR & Expected Shortfall models: Historical, Parametric, Monte Carlo."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm

import config


@dataclass
class RiskResult:
    method: str
    confidence: float
    horizon_days: int
    var_pct: float          # VaR as a positive fraction of portfolio value
    es_pct: float           # Expected Shortfall as a positive fraction
    portfolio_value: float
    simulated_returns: np.ndarray | None = None

    @property
    def var_dollar(self) -> float:
        return self.var_pct * self.portfolio_value

    @property
    def es_dollar(self) -> float:
        return self.es_pct * self.portfolio_value

    def as_row(self) -> dict:
        return {
            "Method": self.method,
            "Confidence": f"{self.confidence:.0%}",
            "Horizon (days)": self.horizon_days,
            "VaR (%)": round(self.var_pct * 100, 4),
            "ES (%)": round(self.es_pct * 100, 4),
            "VaR ($)": round(self.var_dollar, 2),
            "ES ($)": round(self.es_dollar, 2),
        }


def _scale_horizon(value: float, horizon: int) -> float:
    """Square-root-of-time scaling for independent daily shocks."""
    return value * np.sqrt(horizon)


def historical_var_es(
    port_returns: pd.Series,
    confidence: float = config.CONFIDENCE_LEVEL,
    horizon: int = config.HORIZON_DAYS,
    portfolio_value: float = config.PORTFOLIO_VALUE,
) -> RiskResult:
    """Non-parametric historical simulation."""
    losses = -port_returns.values  # express as losses (positive = loss)
    quantile = np.quantile(losses, confidence)
    tail = losses[losses >= quantile]
    es = tail.mean() if tail.size else quantile
    return RiskResult(
        method="Historical",
        confidence=confidence,
        horizon_days=horizon,
        var_pct=_scale_horizon(quantile, horizon),
        es_pct=_scale_horizon(es, horizon),
        portfolio_value=portfolio_value,
        simulated_returns=-losses,
    )


def parametric_var_es(
    asset_returns: pd.DataFrame,
    weights: dict | None = None,
    confidence: float = config.CONFIDENCE_LEVEL,
    horizon: int = config.HORIZON_DAYS,
    portfolio_value: float = config.PORTFOLIO_VALUE,
) -> RiskResult:
    """Variance-covariance (delta-normal) VaR/ES assuming Gaussian returns."""
    weights = weights or config.WEIGHTS
    w = np.array([weights[c] for c in asset_returns.columns], dtype=float)
    w /= w.sum()

    cov = asset_returns.cov().values
    mu_vec = asset_returns.mean().values
    mu = float(w @ mu_vec)
    sigma = float(np.sqrt(w @ cov @ w))

    z = norm.ppf(confidence)
    var_pct = -(mu - z * sigma)
    # Gaussian ES closed-form
    es_pct = -(mu - sigma * norm.pdf(z) / (1 - confidence))
    return RiskResult(
        method="Parametric",
        confidence=confidence,
        horizon_days=horizon,
        var_pct=_scale_horizon(var_pct, horizon),
        es_pct=_scale_horizon(es_pct, horizon),
        portfolio_value=portfolio_value,
    )


def monte_carlo_var_es(
    asset_returns: pd.DataFrame,
    weights: dict | None = None,
    confidence: float = config.CONFIDENCE_LEVEL,
    horizon: int = config.HORIZON_DAYS,
    iterations: int = config.MC_ITERATIONS,
    portfolio_value: float = config.PORTFOLIO_VALUE,
    seed: int = config.RANDOM_SEED,
) -> RiskResult:
    """Monte Carlo simulation using a multivariate-normal fit to the assets."""
    weights = weights or config.WEIGHTS
    cols = list(asset_returns.columns)
    w = np.array([weights[c] for c in cols], dtype=float)
    w /= w.sum()

    mu = asset_returns.mean().values
    cov = asset_returns.cov().values

    rng = np.random.default_rng(seed)
    # Simulate `horizon`-day aggregated returns for each of `iterations` paths.
    shocks = rng.multivariate_normal(mu, cov, size=(iterations, horizon))
    horizon_rets = shocks.sum(axis=1)  # approx log-return summation
    port_paths = horizon_rets @ w

    losses = -port_paths
    var_pct = float(np.quantile(losses, confidence))
    es_pct = float(losses[losses >= var_pct].mean())
    return RiskResult(
        method="Monte Carlo",
        confidence=confidence,
        horizon_days=horizon,
        var_pct=var_pct,
        es_pct=es_pct,
        portfolio_value=portfolio_value,
        simulated_returns=port_paths,
    )


def compare_methods(
    asset_returns: pd.DataFrame,
    port_returns: pd.Series,
    weights: dict | None = None,
    confidence: float = config.CONFIDENCE_LEVEL,
    horizon: int = config.HORIZON_DAYS,
    portfolio_value: float = config.PORTFOLIO_VALUE,
) -> tuple[pd.DataFrame, dict[str, RiskResult]]:
    """Run all three methodologies and return a tidy comparison table."""
    results = {
        "Historical": historical_var_es(port_returns, confidence, horizon, portfolio_value),
        "Parametric": parametric_var_es(asset_returns, weights, confidence, horizon, portfolio_value),
        "Monte Carlo": monte_carlo_var_es(
            asset_returns, weights, confidence, horizon, portfolio_value=portfolio_value
        ),
    }
    table = pd.DataFrame([r.as_row() for r in results.values()])
    return table, results
