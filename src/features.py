"""
features.py
============
Feature engineering for regime detection:
  - Rolling average pairwise correlation across the equity universe
  - Rolling realized volatility (cross-sectional average, annualized)
  - Sector dispersion (cross-sectional std of sector-average returns)
  - Macro indicators: VIX level (z-scored), yield-spread (z-scored),
    DXY momentum (z-scored)

All features are aligned to a common daily DatetimeIndex and returned as a
single design matrix ready for the HMM.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    def __init__(self, config: dict):
        self.config = config
        self.fcfg = config["features"]

    # ------------------------------------------------------------------
    def build_features(
        self,
        prices: pd.DataFrame,
        macro: pd.DataFrame,
        sectors: pd.Series,
    ) -> pd.DataFrame:
        returns = prices.pct_change()

        avg_corr = self._rolling_avg_pairwise_corr(returns, self.fcfg["corr_window"])
        realized_vol = self._rolling_realized_vol(returns, self.fcfg["vol_window"])
        sector_disp = self._sector_dispersion(returns, sectors, self.fcfg["dispersion_window"])

        macro_feats = self._macro_features(macro)

        df = pd.concat(
            [avg_corr, realized_vol, sector_disp, macro_feats], axis=1
        )
        df = df.dropna(how="any")
        return df

    # ------------------------------------------------------------------
    @staticmethod
    def _rolling_avg_pairwise_corr(returns: pd.DataFrame, window: int) -> pd.Series:
        """
        Efficient rolling average pairwise correlation using the identity:
        avg_pairwise_corr = (sum(corr_matrix) - n) / (n^2 - n)
        computed via rolling correlation of each asset with the cross-
        sectional mean return as a fast proxy is avoided here in favor of a
        true (but efficient) pairwise computation using rolling covariance
        of standardized returns.
        """
        n = returns.shape[1]
        # standardize returns within each rolling window via rolling z-score
        roll_mean = returns.rolling(window).mean()
        roll_std = returns.rolling(window).std()
        z = (returns - roll_mean) / roll_std.replace(0, np.nan)

        # average correlation ~ variance of the cross-sectional average of
        # standardized returns (since for standardized vars,
        # Var(mean) = (1/n^2) * sum_i sum_j Cov(z_i, z_j) with Var(z_i)=1
        # => avg_corr = (n * Var(mean) - 1) / (n - 1)
        cross_mean = z.mean(axis=1)
        roll_var_of_mean = cross_mean.rolling(window).var()
        avg_corr = (n * roll_var_of_mean - 1.0) / (n - 1.0)
        avg_corr = avg_corr.clip(-1.0, 1.0)
        avg_corr.name = "avg_pairwise_corr"
        return avg_corr

    @staticmethod
    def _rolling_realized_vol(returns: pd.DataFrame, window: int) -> pd.Series:
        trading_days = 252
        cross_sectional_mean_ret = returns.mean(axis=1)
        vol = cross_sectional_mean_ret.rolling(window).std() * np.sqrt(trading_days)
        vol.name = "realized_vol"
        return vol

    @staticmethod
    def _sector_dispersion(returns: pd.DataFrame, sectors: pd.Series, window: int) -> pd.Series:
        sector_returns = {}
        for sector in sectors.unique():
            cols = [c for c in returns.columns if sectors.get(c) == sector]
            if cols:
                sector_returns[sector] = returns[cols].mean(axis=1)
        sector_df = pd.DataFrame(sector_returns)
        rolling_mean_sector = sector_df.rolling(window).mean()
        dispersion = rolling_mean_sector.std(axis=1)
        dispersion.name = "sector_dispersion"
        return dispersion

    # ------------------------------------------------------------------
    def _macro_features(self, macro: pd.DataFrame) -> pd.DataFrame:
        z_window = self.fcfg["macro_zscore_window"]
        out = pd.DataFrame(index=macro.index)

        out["vix_z"] = self._zscore(macro["vix"], z_window)

        if "yield_spread" in macro.columns:
            out["yield_spread_z"] = self._zscore(macro["yield_spread"], z_window)
        else:
            spread = macro.get("us10y", pd.Series(index=macro.index, dtype=float)) - macro.get(
                "us2y", pd.Series(index=macro.index, dtype=float)
            )
            out["yield_spread_z"] = self._zscore(spread, z_window)

        dxy_mom = macro["dxy"].pct_change(self.fcfg["returns_window"])
        out["dxy_mom_z"] = self._zscore(dxy_mom, z_window)

        return out

    @staticmethod
    def _zscore(series: pd.Series, window: int) -> pd.Series:
        roll_mean = series.rolling(window, min_periods=max(5, window // 5)).mean()
        roll_std = series.rolling(window, min_periods=max(5, window // 5)).std()
        z = (series - roll_mean) / roll_std.replace(0, np.nan)
        return z
