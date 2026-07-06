"""
data_loader.py
================
Handles all market/macro data acquisition for the regime-detection pipeline.

Primary source: Yahoo Finance (via `yfinance`).
Fallback: a deterministic synthetic-data generator that mimics realistic
equity/macro dynamics (regime-switching volatility & correlation), so the
full pipeline remains runnable end-to-end in environments without internet
access to Yahoo Finance (e.g. CI, sandboxed research environments).

The fallback is controlled by `config['data']['use_synthetic_fallback']`
and is only triggered if the live download fails or returns empty data.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")


class DataLoader:
    """Downloads and caches equity + macro data required for regime detection."""

    def __init__(self, config: dict):
        self.config = config
        self.data_cfg = config["data"]
        self.cache_dir = self.data_cfg.get("cache_dir", "results/data_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

        self.start_date = self.data_cfg["start_date"]
        self.end_date = self.data_cfg["end_date"]
        self.tickers: List[str] = self.data_cfg["tickers"][: self.data_cfg["n_stocks"]]
        self.macro_tickers: Dict[str, str] = self.data_cfg["macro_tickers"]
        self.use_synthetic_fallback = self.data_cfg.get("use_synthetic_fallback", True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """
        Returns
        -------
        prices : DataFrame (date x ticker) adjusted close prices for equities
        macro  : DataFrame (date x macro_field) with vix, dxy, us10y, us2y, yield_spread
        sectors: Series (ticker -> sector name)
        """
        prices = self._load_equity_prices()
        macro = self._load_macro_data(index=prices.index)
        sectors = self._load_sector_map(prices.columns.tolist())
        return prices, macro, sectors

    # ------------------------------------------------------------------
    # Equity prices
    # ------------------------------------------------------------------
    def _load_equity_prices(self) -> pd.DataFrame:
        cache_path = os.path.join(self.cache_dir, "equity_prices.parquet")
        if os.path.exists(cache_path):
            logger.info("Loading cached equity prices from %s", cache_path)
            return pd.read_parquet(cache_path)

        prices = None
        try:
            import yfinance as yf

            logger.info("Downloading %d tickers from Yahoo Finance...", len(self.tickers))
            raw = yf.download(
                self.tickers,
                start=self.start_date,
                end=self.end_date,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if isinstance(raw.columns, pd.MultiIndex):
                prices = raw["Close"]
            else:
                prices = raw[["Close"]]
                prices.columns = self.tickers
            prices = prices.dropna(axis=1, how="all")
            if prices.empty:
                raise ValueError("Empty dataframe returned by yfinance")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live download failed (%s).", exc)
            if not self.use_synthetic_fallback:
                raise
            logger.warning("Falling back to synthetic equity data generator.")
            prices = self._synthetic_equity_prices()

        prices = prices.ffill().dropna(how="all")
        prices.to_parquet(cache_path)
        return prices

    # ------------------------------------------------------------------
    # Macro data
    # ------------------------------------------------------------------
    def _load_macro_data(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        cache_path = os.path.join(self.cache_dir, "macro_data.parquet")
        if os.path.exists(cache_path):
            logger.info("Loading cached macro data from %s", cache_path)
            macro = pd.read_parquet(cache_path)
            return macro.reindex(index).ffill().bfill()

        macro = None
        try:
            import yfinance as yf

            logger.info("Downloading macro series from Yahoo Finance...")
            series = {}
            for name, ticker in self.macro_tickers.items():
                data = yf.download(
                    ticker, start=self.start_date, end=self.end_date,
                    auto_adjust=True, progress=False,
                )["Close"]
                series[name] = data
            macro = pd.DataFrame(series)
            if macro.empty or macro.isna().all().all():
                raise ValueError("Empty macro dataframe")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live macro download failed (%s).", exc)
            if not self.use_synthetic_fallback:
                raise
            logger.warning("Falling back to synthetic macro data generator.")
            macro = self._synthetic_macro_data(index)

        macro = macro.reindex(index).ffill().bfill()
        # US 10Y-2Y style spread. ^IRX is a 13-week bill proxy in real Yahoo data;
        # used here purely as a short-rate proxy to build a spread feature.
        if "us10y" in macro.columns and "us2y" in macro.columns:
            macro["yield_spread"] = macro["us10y"] - macro["us2y"]
        macro.to_parquet(cache_path)
        return macro

    # ------------------------------------------------------------------
    # Sector map
    # ------------------------------------------------------------------
    def _load_sector_map(self, tickers: List[str]) -> pd.Series:
        cache_path = os.path.join(self.cache_dir, "sector_map.parquet")
        if os.path.exists(cache_path):
            s = pd.read_parquet(cache_path)["sector"]
            return s

        sectors = {}
        try:
            import yfinance as yf

            for t in tickers:
                try:
                    info = yf.Ticker(t).info
                    sectors[t] = info.get("sector", "Unknown")
                except Exception:  # noqa: BLE001
                    sectors[t] = "Unknown"
            if all(v == "Unknown" for v in sectors.values()):
                raise ValueError("No sector info retrieved")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sector metadata download failed (%s). Using static fallback map.", exc)
            sectors = self._synthetic_sector_map(tickers)

        s = pd.Series(sectors, name="sector")
        s.to_frame().to_parquet(cache_path)
        return s

    # ------------------------------------------------------------------
    # Synthetic fallback generators
    # ------------------------------------------------------------------
    def _synthetic_equity_prices(self) -> pd.DataFrame:
        """
        Generates realistic regime-switching synthetic equity prices:
        alternates between low-vol/low-corr ("calm"), medium, and
        high-vol/high-corr ("crisis") regimes using a hidden 3-state chain,
        so the downstream HMM has genuine structure to recover.
        """
        rng = np.random.default_rng(self.config["hmm"].get("random_state", 42))
        dates = pd.bdate_range(self.start_date, self.end_date)
        n_days = len(dates)
        n_assets = len(self.tickers)

        # Simulate hidden regime path (0=calm,1=normal,2=crisis)
        trans = np.array([[0.98, 0.019, 0.001],
                           [0.02, 0.96, 0.02],
                           [0.01, 0.04, 0.95]])
        state = 1
        states = np.zeros(n_days, dtype=int)
        for i in range(n_days):
            states[i] = state
            state = rng.choice(3, p=trans[state])

        regime_vol = {0: 0.008, 1: 0.013, 2: 0.028}
        regime_corr = {0: 0.15, 1: 0.35, 2: 0.75}
        regime_drift = {0: 0.0006, 1: 0.0003, 2: -0.0008}

        # factor model: common factor + idiosyncratic noise, correlation set by regime
        common_factor = rng.standard_normal(n_days)
        betas = rng.uniform(0.6, 1.4, size=n_assets)

        returns = np.zeros((n_days, n_assets))
        for i in range(n_days):
            s = states[i]
            rho = regime_corr[s]
            vol = regime_vol[s]
            drift = regime_drift[s]
            idio = rng.standard_normal(n_assets)
            shared = common_factor[i]
            returns[i, :] = drift + vol * (np.sqrt(rho) * shared * betas + np.sqrt(1 - rho) * idio)

        prices = 100 * np.exp(np.cumsum(returns, axis=0))
        df = pd.DataFrame(prices, index=dates, columns=self.tickers)
        # stash the ground-truth states for optional validation
        self._synthetic_states = pd.Series(states, index=dates, name="true_state")
        return df

    def _synthetic_macro_data(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        n = len(index)
        states = getattr(self, "_synthetic_states", None)
        if states is not None:
            states = states.reindex(index).ffill().bfill().values.astype(int)
        else:
            states = rng.integers(0, 3, size=n)

        vix_level = {0: 13, 1: 19, 2: 34}
        vix = np.array([vix_level[s] for s in states]) + rng.normal(0, 1.5, n)
        vix = np.clip(vix, 9, 80)

        us10y = 2.5 + np.cumsum(rng.normal(0, 0.01, n))
        spread_shift = {0: 1.0, 1: 0.3, 2: -0.4}
        us2y = us10y - np.array([spread_shift[s] for s in states]) - rng.normal(0, 0.05, n)

        dxy = 100 + np.cumsum(rng.normal(0, 0.15, n)) + np.array(
            [{0: -0.2, 1: 0.0, 2: 0.5}[s] for s in states]
        ).cumsum() * 0.05

        macro = pd.DataFrame(
            {"vix": vix, "dxy": dxy, "us10y": us10y, "us2y": us2y}, index=index
        )
        return macro

    @staticmethod
    def _synthetic_sector_map(tickers: List[str]) -> Dict[str, str]:
        # Static, reasonably accurate GICS sector assignment for the default universe.
        mapping = {
            "AAPL": "Technology", "MSFT": "Technology", "AMZN": "Consumer Cyclical",
            "GOOGL": "Communication Services", "META": "Communication Services",
            "NVDA": "Technology", "TSLA": "Consumer Cyclical", "JPM": "Financial Services",
            "BAC": "Financial Services", "WFC": "Financial Services", "GS": "Financial Services",
            "MS": "Financial Services", "V": "Financial Services", "MA": "Financial Services",
            "UNH": "Healthcare", "JNJ": "Healthcare", "PFE": "Healthcare", "MRK": "Healthcare",
            "ABBV": "Healthcare", "LLY": "Healthcare", "XOM": "Energy", "CVX": "Energy",
            "COP": "Energy", "SLB": "Energy", "PG": "Consumer Defensive", "KO": "Consumer Defensive",
            "PEP": "Consumer Defensive", "WMT": "Consumer Defensive", "COST": "Consumer Defensive",
            "HD": "Consumer Cyclical", "MCD": "Consumer Cyclical", "NKE": "Consumer Cyclical",
            "DIS": "Communication Services", "CMCSA": "Communication Services", "VZ": "Communication Services",
            "T": "Communication Services", "INTC": "Technology", "CSCO": "Technology", "IBM": "Technology",
            "ORCL": "Technology", "CRM": "Technology", "ADBE": "Technology", "BA": "Industrials",
            "CAT": "Industrials", "GE": "Industrials", "HON": "Industrials", "UPS": "Industrials",
            "LIN": "Basic Materials", "NEE": "Utilities", "DUK": "Utilities",
        }
        return {t: mapping.get(t, "Unknown") for t in tickers}
