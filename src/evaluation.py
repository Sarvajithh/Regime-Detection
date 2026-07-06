"""
evaluation.py
=============
Performance evaluation utilities:
  - Sharpe Ratio (annualized, excess of risk-free rate)
  - Maximum Drawdown
  - Calmar Ratio (annualized return / |max drawdown|)
  - Turnover (average daily L1 change in portfolio weights)

Includes regime-conditional evaluation: metrics computed separately within
each HMM-detected regime, plus an overall full-sample summary.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


class PerformanceEvaluator:
    def __init__(self, config: dict):
        self.config = config
        self.ecfg = config["evaluation"]
        self.rf_annual = self.ecfg.get("risk_free_rate_annual", 0.02)
        self.trading_days = self.ecfg.get("trading_days_per_year", 252)

    # ------------------------------------------------------------------
    def sharpe_ratio(self, returns: pd.Series) -> float:
        returns = returns.dropna()
        if returns.std() == 0 or len(returns) < 2:
            return np.nan
        rf_daily = self.rf_annual / self.trading_days
        excess = returns - rf_daily
        return float(np.sqrt(self.trading_days) * excess.mean() / excess.std())

    def max_drawdown(self, returns: pd.Series) -> float:
        returns = returns.dropna()
        if returns.empty:
            return np.nan
        cum = (1 + returns).cumprod()
        running_max = cum.cummax()
        drawdown = cum / running_max - 1.0
        return float(drawdown.min())

    def calmar_ratio(self, returns: pd.Series) -> float:
        returns = returns.dropna()
        if returns.empty:
            return np.nan
        n_years = len(returns) / self.trading_days
        if n_years <= 0:
            return np.nan
        total_return = (1 + returns).prod()
        ann_return = total_return ** (1 / n_years) - 1
        mdd = self.max_drawdown(returns)
        if mdd == 0 or np.isnan(mdd):
            return np.nan
        return float(ann_return / abs(mdd))

    def annualized_return(self, returns: pd.Series) -> float:
        returns = returns.dropna()
        if returns.empty:
            return np.nan
        n_years = len(returns) / self.trading_days
        if n_years <= 0:
            return np.nan
        total_return = (1 + returns).prod()
        return float(total_return ** (1 / n_years) - 1)

    def annualized_vol(self, returns: pd.Series) -> float:
        returns = returns.dropna()
        if returns.empty:
            return np.nan
        return float(returns.std() * np.sqrt(self.trading_days))

    def turnover(self, weights: pd.DataFrame) -> float:
        """Average daily L1 turnover: sum(|w_t - w_{t-1}|) / 2, averaged over time."""
        if weights.empty:
            return np.nan
        delta = weights.diff().abs().sum(axis=1) / 2.0
        return float(delta.mean())

    # ------------------------------------------------------------------
    def summarize(self, returns: pd.Series, weights: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        out = {
            "Sharpe": self.sharpe_ratio(returns),
            "MaxDrawdown": self.max_drawdown(returns),
            "Calmar": self.calmar_ratio(returns),
            "AnnReturn": self.annualized_return(returns),
            "AnnVol": self.annualized_vol(returns),
            "NumDays": int(returns.dropna().shape[0]),
        }
        if weights is not None:
            out["Turnover"] = self.turnover(weights.reindex(returns.index).fillna(0.0))
        return out

    # ------------------------------------------------------------------
    def regime_conditional_summary(
        self,
        returns: pd.Series,
        regimes: pd.Series,
        weights: Optional[pd.DataFrame] = None,
        regime_names: Optional[Dict[int, str]] = None,
    ) -> pd.DataFrame:
        aligned = pd.concat([returns.rename("ret"), regimes.rename("regime")], axis=1).dropna()
        rows = []
        for regime_val, sub in aligned.groupby("regime"):
            sub_returns = sub["ret"]
            sub_weights = None
            if weights is not None:
                sub_weights = weights.reindex(sub_returns.index).fillna(0.0)
            metrics = self.summarize(sub_returns, sub_weights)
            label = regime_names.get(regime_val, f"State {regime_val}") if regime_names else regime_val
            metrics["Regime"] = label
            rows.append(metrics)

        overall = self.summarize(returns, weights)
        overall["Regime"] = "Full Sample"
        rows.append(overall)

        df = pd.DataFrame(rows).set_index("Regime")
        cols = ["Sharpe", "MaxDrawdown", "Calmar", "AnnReturn", "AnnVol", "Turnover", "NumDays"]
        cols = [c for c in cols if c in df.columns]
        return df[cols]
