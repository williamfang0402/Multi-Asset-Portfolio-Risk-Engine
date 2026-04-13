"""Configuration for the Multi-Asset Portfolio Risk Engine."""
from __future__ import annotations

# Portfolio tickers and weights (equity / fixed-income)
TICKERS = ["SPY", "TLT"]
WEIGHTS = {"SPY": 0.60, "TLT": 0.40}

# Historical data window
START_DATE = "2015-01-01"
END_DATE = None  # None -> today

# Portfolio dollar value for VaR/ES reporting
PORTFOLIO_VALUE = 1_000_000.0

# Confidence level (e.g. 0.95 => 95% VaR / ES)
CONFIDENCE_LEVEL = 0.95

# Holding horizon in trading days
HORIZON_DAYS = 1

# Monte Carlo iterations
MC_ITERATIONS = 10_000

# Reproducibility
RANDOM_SEED = 42

# Output directory (created automatically)
OUTPUT_DIR = "outputs"
