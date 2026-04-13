# Multi-Asset Portfolio Risk Engine

A Python-based risk engine that quantifies and stress-tests exposure for a
multi-asset portfolio of equities (**SPY**) and long-duration Treasuries
(**TLT**). The engine computes **Value at Risk (VaR)** and **Expected
Shortfall (ES)** using three complementary methodologies, runs a suite of
macroeconomic stress scenarios, and produces publication-quality charts.

---

## Features

- **Three VaR/ES methodologies**
  - Historical Simulation (non-parametric, empirical quantiles)
  - Parametric / Variance–Covariance (delta-normal, closed-form Gaussian ES)
  - Monte Carlo Simulation (multivariate-normal, 10,000+ iterations)
- **Stress testing module** — interest rate hikes (+100bp / +200bp),
  volatility spikes, stagflation, and flight-to-quality regimes, each applied
  as an instantaneous shock plus a stressed Monte Carlo re-pricing.
- **Data layer** — automatic download of adjusted prices via `yfinance`,
  local CSV caching, and portfolio aggregation with configurable weights.
- **Visualisations** — price history, return distributions, correlation
  heatmap, VaR/ES overlay, Monte Carlo histogram, stress panel, and rolling
  annualised volatility.
- **Reproducible** — seeded RNG, deterministic output artefacts.

---

## Project Structure

```
Multi-Asset Portfolio Risk Engine Project/
├── config.py            # Tickers, weights, confidence level, horizon, MC iterations
├── data_loader.py       # yfinance download, return computation, summary statistics
├── risk_models.py       # Historical / Parametric / Monte Carlo VaR & ES
├── stress_test.py       # Scenario definitions and stressed MC simulation
├── visualization.py     # Matplotlib & Seaborn chart factory
├── main.py              # Orchestrator — runs the full pipeline
├── requirements.txt     # Python dependencies
└── outputs/             # Auto-generated CSVs and PNG charts (created on first run)
```

### Module overview

| Module | Purpose |
| --- | --- |
| `config.py` | Central configuration: `TICKERS`, `WEIGHTS`, `CONFIDENCE_LEVEL`, `HORIZON_DAYS`, `MC_ITERATIONS`, `PORTFOLIO_VALUE`, `OUTPUT_DIR`. |
| `data_loader.py` | `download_prices`, `compute_returns`, `portfolio_returns`, `load_portfolio`, `summary_statistics`. Caches downloaded prices in `outputs/price_cache.csv`. |
| `risk_models.py` | `RiskResult` dataclass; `historical_var_es`, `parametric_var_es`, `monte_carlo_var_es`, and `compare_methods` for a side-by-side table. |
| `stress_test.py` | `Scenario` dataclass, `DEFAULT_SCENARIOS` library, `apply_instant_shock`, `stress_monte_carlo`, and `run_stress_suite`. |
| `visualization.py` | One function per chart; every plot is saved to `outputs/`. |
| `main.py` | Loads data, runs all three VaR/ES models, runs the stress suite, and renders every chart. |

---

## Requirements

- Python **3.10+**
- Packages (see `requirements.txt`):
  - `numpy`, `pandas`, `scipy`
  - `matplotlib`, `seaborn`
  - `yfinance`
- An internet connection on first run (to download price history from Yahoo
  Finance). Subsequent runs use the local cache at `outputs/price_cache.csv`.

---

## Installation

```bash
# From the project root
cd "Multi-Asset Portfolio Risk Engine Project"

# (Recommended) create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Engine

Run the full pipeline with a single command:

```bash
python3 main.py
```

This will:

1. Download (or load from cache) SPY and TLT adjusted closes.
2. Print asset- and portfolio-level summary statistics.
3. Compute 95% 1-day VaR and ES under all three methodologies and print the
   comparison table.
4. Run every scenario in `DEFAULT_SCENARIOS` and print the stress summary.
5. Save CSVs and PNG charts into the `outputs/` directory.

### Example output snippet

```
     Method Confidence  Horizon (days)  VaR (%)  ES (%)  VaR ($)   ES ($)
 Historical        95%               1   1.0957  1.6791 10956.74 16791.20
 Parametric        95%               1   1.1289  1.4243 11289.33 14243.09
Monte Carlo        95%               1   1.1191  1.4335 11191.00 14334.90
```

### Generated artefacts

After a successful run, `outputs/` will contain:

- `var_comparison.csv`, `stress_summary.csv`
- `prices.png`, `return_distributions.png`, `correlation.png`
- `var_comparison.png`, `monte_carlo.png`
- `stress_results.png`, `rolling_volatility.png`
- `price_cache.csv` (used to skip the yfinance download on subsequent runs)

---

## Configuration

All tunable parameters live in `config.py`. Common edits:

```python
TICKERS = ["SPY", "TLT"]
WEIGHTS = {"SPY": 0.60, "TLT": 0.40}

START_DATE = "2015-01-01"
END_DATE   = None                 # None -> today

PORTFOLIO_VALUE  = 1_000_000.0
CONFIDENCE_LEVEL = 0.95           # 95% -> change to 0.99 for 99% VaR/ES
HORIZON_DAYS     = 1              # e.g. 10 for 10-day VaR
MC_ITERATIONS    = 10_000
RANDOM_SEED      = 42
```

To add a new stress scenario, append to `DEFAULT_SCENARIOS` in
`stress_test.py`:

```python
Scenario(
    name="Oil Shock",
    description="Energy-driven equity sell-off with modest bond rally.",
    shocks={"SPY": -0.09, "TLT": 0.02},
    vol_multiplier=1.6,
)
```

---

## Using the Modules Programmatically

Each module is importable on its own:

```python
import data_loader, risk_models, stress_test, visualization as viz

prices, returns, port = data_loader.load_portfolio()
table, results = risk_models.compare_methods(returns, port)
print(table)

summary, dists = stress_test.run_stress_suite(returns)
viz.plot_stress_results(summary, dists)
```

---

## Methodology Notes

- **Horizon scaling** — single-day VaR/ES are scaled to longer horizons using
  the square-root-of-time rule (valid under the i.i.d. Gaussian assumption).
- **Parametric ES** — computed in closed form as
  `μ − σ · φ(z) / (1 − α)` where `φ` is the standard normal PDF.
- **Monte Carlo** — returns are simulated from a multivariate-normal fit to
  the historical asset returns; horizon aggregation is by summation of daily
  shocks (log-return approximation).
- **Stress MC** — combines a deterministic instantaneous shock with residual
  noise whose covariance is scaled by the scenario's `vol_multiplier`.

---

## Troubleshooting

- **`yfinance` download fails** — delete `outputs/price_cache.csv` and retry,
  or check your network. The cache is automatically rebuilt.
- **Empty or stale cache** — remove `outputs/price_cache.csv` to force a
  fresh download on the next run.
- **Missing dependencies** — re-run `pip install -r requirements.txt` inside
  your virtual environment.

---

## License

For educational and research use.
