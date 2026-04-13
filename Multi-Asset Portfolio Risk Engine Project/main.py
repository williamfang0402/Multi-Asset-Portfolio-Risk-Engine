"""Orchestrator: run the full Multi-Asset Portfolio Risk Engine pipeline."""
from __future__ import annotations

import os
import pandas as pd

import config
import data_loader
import risk_models
import stress_test
import visualization as viz


def _banner(text: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {text}")
    print("=" * 72)


def main() -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    _banner("Loading market data")
    prices, returns, port_returns = data_loader.load_portfolio()
    print(f"Loaded {len(prices):,} trading days "
          f"({prices.index.min().date()} -> {prices.index.max().date()})")
    print("\nAsset summary statistics:")
    print(data_loader.summary_statistics(returns).round(4))
    print("\nPortfolio summary statistics:")
    print(data_loader.summary_statistics(port_returns).round(4))

    _banner("VaR / ES methodology comparison")
    comparison, results = risk_models.compare_methods(returns, port_returns)
    print(comparison.to_string(index=False))
    comparison.to_csv(os.path.join(config.OUTPUT_DIR, "var_comparison.csv"), index=False)

    _banner("Stress testing")
    stress_summary, stress_dists = stress_test.run_stress_suite(returns)
    print(stress_summary.to_string(index=False))
    stress_summary.to_csv(os.path.join(config.OUTPUT_DIR, "stress_summary.csv"), index=False)

    _banner("Rendering charts")
    paths = [
        viz.plot_price_history(prices),
        viz.plot_return_distributions(returns, port_returns),
        viz.plot_correlation(returns),
        viz.plot_var_comparison(results, port_returns),
        viz.plot_monte_carlo_histogram(
            results["Monte Carlo"].simulated_returns,
            results["Monte Carlo"].var_pct,
            results["Monte Carlo"].es_pct,
        ),
        viz.plot_stress_results(stress_summary, stress_dists),
        viz.plot_rolling_vol(port_returns),
    ]
    for p in paths:
        print(f"  saved {p}")

    _banner("Done")
    print(f"All artefacts written to: {os.path.abspath(config.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
