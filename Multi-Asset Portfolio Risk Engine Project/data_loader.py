"""Data acquisition and return computation for the risk engine.

Downloads adjusted close prices for the configured tickers via yfinance,
computes log and simple returns, and builds the weighted portfolio return
series used throughout the engine.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import yfinance as yf

import config


_CACHE_FILE = os.path.join(config.OUTPUT_DIR, "price_cache.csv")


def download_prices(tickers=None, start=None, end=None, use_cache: bool = True) -> pd.DataFrame:
    """Return a DataFrame of adjusted close prices indexed by date."""
    tickers = tickers or config.TICKERS
    start = start or config.START_DATE
    end = end or config.END_DATE

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    if use_cache and os.path.exists(_CACHE_FILE):
        cached = pd.read_csv(_CACHE_FILE, index_col=0, parse_dates=True)
        if set(tickers).issubset(cached.columns):
            return cached[tickers].dropna()

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False
    )
    # yfinance returns a MultiIndex when multiple tickers are requested.
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna().sort_index()
    prices.to_csv(_CACHE_FILE)
    return prices[tickers]


def compute_returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    """Compute per-asset daily returns."""
    if log:
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()


def portfolio_returns(returns: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    """Aggregate the asset returns into a single weighted portfolio return series."""
    weights = weights or config.WEIGHTS
    w = np.array([weights[t] for t in returns.columns], dtype=float)
    w = w / w.sum()
    port = returns.values @ w
    return pd.Series(port, index=returns.index, name="portfolio")


def load_portfolio() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Convenience wrapper: prices, asset returns, portfolio returns."""
    prices = download_prices()
    rets = compute_returns(prices)
    port = portfolio_returns(rets)
    return prices, rets, port


def summary_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised summary statistics for a returns DataFrame/Series."""
    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    stats = pd.DataFrame(index=returns.columns)
    stats["mean_daily"] = returns.mean()
    stats["std_daily"] = returns.std()
    stats["ann_return"] = returns.mean() * 252
    stats["ann_vol"] = returns.std() * np.sqrt(252)
    stats["sharpe"] = stats["ann_return"] / stats["ann_vol"]
    stats["skew"] = returns.skew()
    stats["kurtosis"] = returns.kurt()
    return stats
