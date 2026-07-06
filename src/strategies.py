"""
strategies.py
=============
Three cross-sectional equity strategies, each returning a daily return
series and a daily portfolio-weight DataFrame (for turnover calculation):

  1. Momentum          - long top-decile trailing-return names, rebalanced periodically
  2. Mean Reversion     - long names with the most negative short-term z-scored return
  3. Carry / Sector Rotation - long the top sectors by trailing sector return
     (a simple, long-only equity proxy for a carry/rotation strategy)

All strategies are long-only, equal-weighted within the selected basket,
and rebalance on a fixed schedule. This keeps the implementation simple,
transparent, and fully reproducible without look-ahead bias (signals use
only information available at t, applied to returns at t+1).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


class StrategyEngine:
    def __init__(self, config: dict, sectors: pd.Series):
        self.config = config
        self.scfg = config["strategies"]
        self.sectors = sectors

    # ------------------------------------------------------------------
    def run_all(self, prices: pd.DataFrame) -> Dict[str, Tuple[pd.Series, pd.DataFrame]]:
        returns = prices.pct_change()
        results = {}
        results["momentum"] = self._momentum(prices, returns)
        results["mean_reversion"] = self._mean_reversion(prices, returns)
        results["carry_sector_rotation"] = self._carry_sector_rotation(prices, returns)
        return results

    # ------------------------------------------------------------------
    def _momentum(self, prices: pd.DataFrame, returns: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
        cfg = self.scfg["momentum"]
        lookback, top_pct, freq = cfg["lookback"], cfg["top_pct"], cfg["rebalance_freq"]

        trailing_ret = prices.pct_change(lookback)
        weights = self._periodic_topk_weights(trailing_ret, top_pct, freq, ascending=False)
        strat_returns = (weights.shift(1) * returns).sum(axis=1)
        strat_returns.name = "momentum"
        return strat_returns, weights

    def _mean_reversion(self, prices: pd.DataFrame, returns: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
        cfg = self.scfg["mean_reversion"]
        lookback, z_window, top_pct, freq = (
            cfg["lookback"], cfg["zscore_window"], cfg["top_pct"], cfg["rebalance_freq"]
        )
        short_ret = prices.pct_change(lookback)
        roll_mean = short_ret.rolling(z_window).mean()
        roll_std = short_ret.rolling(z_window).std()
        z = (short_ret - roll_mean) / roll_std.replace(0, np.nan)

        # go long the most negative z-score names (expect reversion upward)
        weights = self._periodic_topk_weights(z, top_pct, freq, ascending=True)
        strat_returns = (weights.shift(1) * returns).sum(axis=1)
        strat_returns.name = "mean_reversion"
        return strat_returns, weights

    def _carry_sector_rotation(self, prices: pd.DataFrame, returns: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
        cfg = self.scfg["carry_sector_rotation"]
        lookback, n_long, freq = cfg["lookback"], cfg["n_sectors_long"], cfg["rebalance_freq"]

        trailing_ret = prices.pct_change(lookback)
        sector_trailing = pd.DataFrame(
            {s: trailing_ret[[c for c in prices.columns if self.sectors.get(c) == s]].mean(axis=1)
             for s in self.sectors.unique()}
        )

        rebal_dates = trailing_ret.index[::freq]
        weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        current_w = pd.Series(0.0, index=prices.columns)

        for i, date in enumerate(prices.index):
            if date in rebal_dates and date in sector_trailing.index:
                row = sector_trailing.loc[date].dropna()
                if len(row) >= n_long:
                    top_sectors = row.sort_values(ascending=False).head(n_long).index.tolist()
                    members = [c for c in prices.columns if self.sectors.get(c) in top_sectors]
                    current_w = pd.Series(0.0, index=prices.columns)
                    if members:
                        current_w[members] = 1.0 / len(members)
            weights.loc[date] = current_w

        strat_returns = (weights.shift(1) * returns).sum(axis=1)
        strat_returns.name = "carry_sector_rotation"
        return strat_returns, weights

    # ------------------------------------------------------------------
    @staticmethod
    def _periodic_topk_weights(
        signal: pd.DataFrame, top_pct: float, freq: int, ascending: bool
    ) -> pd.DataFrame:
        """Equal-weight the top `top_pct` fraction of names by `signal`,
        rebalanced every `freq` trading days, held constant in between."""
        rebal_dates = set(signal.index[::freq])
        weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
        current_w = pd.Series(0.0, index=signal.columns)
        k = max(1, int(len(signal.columns) * top_pct))

        for date in signal.index:
            if date in rebal_dates:
                row = signal.loc[date].dropna()
                if len(row) >= k:
                    chosen = row.sort_values(ascending=ascending).head(k).index.tolist()
                    current_w = pd.Series(0.0, index=signal.columns)
                    current_w[chosen] = 1.0 / k
            weights.loc[date] = current_w
        return weights
