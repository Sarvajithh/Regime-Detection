"""
portfolio.py
============
Builds a regime-switching portfolio that dynamically allocates across the
three underlying strategies (momentum, mean reversion, carry/sector
rotation) using the HMM's smoothed posterior regime probabilities as
allocation weights, versus a static equal-weight baseline across the same
three strategies.

Allocation logic
-----------------
For each day t, the regime-switching portfolio's weight on strategy s is:

    w_s(t) = sum_r  P(regime = r | data up to t) * pref[s, r]

where `pref[s, r]` is a preference matrix (rows sum to 1 per regime)
encoding which strategy is favored in which regime, calibrated using
well-established stylized facts:
  - Low-Vol / Calm regime  -> favor Momentum (trending, low-vol grind-up markets)
  - Neutral regime          -> favor Carry / Sector Rotation (balanced, rotation-friendly)
  - High-Vol / Crisis regime-> favor Mean Reversion (sharp reversals, dislocations)

The resulting strategy weights are then normalized to sum to 1 and applied
to the daily strategy returns; transaction costs are charged on turnover of
both the underlying strategies (already embedded in their own return
streams' turnover assumptions are ignored at the security level - cost
here is charged at the strategy-allocation level for the regime-switch
overlay only) using `config['portfolio']['transaction_cost_bps']`.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


DEFAULT_PREFERENCE_MATRIX = {
    # regime index -> {strategy: weight}, rows sum to 1
    0: {"momentum": 0.6, "mean_reversion": 0.1, "carry_sector_rotation": 0.3},   # Low-Vol/Calm
    1: {"momentum": 0.3, "mean_reversion": 0.2, "carry_sector_rotation": 0.5},   # Neutral
    2: {"momentum": 0.1, "mean_reversion": 0.7, "carry_sector_rotation": 0.2},   # High-Vol/Crisis
}


class RegimeSwitchingPortfolio:
    def __init__(self, config: dict, preference_matrix: Dict[int, Dict[str, float]] = None):
        self.config = config
        self.pcfg = config["portfolio"]
        self.cost_bps = self.pcfg.get("transaction_cost_bps", 5)
        self.pref_matrix = preference_matrix or DEFAULT_PREFERENCE_MATRIX

    # ------------------------------------------------------------------
    def build(
        self,
        strategy_returns: pd.DataFrame,
        posteriors: pd.DataFrame,
    ) -> Dict[str, pd.Series]:
        """
        Parameters
        ----------
        strategy_returns : DataFrame with columns [momentum, mean_reversion, carry_sector_rotation]
        posteriors        : DataFrame with columns [P(state_0), P(state_1), P(state_2)]

        Returns
        -------
        dict with keys: 'regime_switching', 'equal_weight', 'strategy_weights'
        """
        strategies = list(strategy_returns.columns)
        idx = strategy_returns.index.intersection(posteriors.index)
        strategy_returns = strategy_returns.loc[idx]
        posteriors = posteriors.loc[idx]

        n_states = posteriors.shape[1]
        pref_array = np.array(
            [[self.pref_matrix[r].get(s, 0.0) for s in strategies] for r in range(n_states)]
        )  # shape (n_states, n_strategies)

        # daily strategy weights = posterior_probs (n_days x n_states) @ pref_array (n_states x n_strategies)
        raw_weights = posteriors.values @ pref_array
        raw_weights = raw_weights / raw_weights.sum(axis=1, keepdims=True)
        strategy_weights = pd.DataFrame(raw_weights, index=idx, columns=strategies)

        gross_returns = (strategy_weights.shift(1).fillna(1.0 / len(strategies)) * strategy_returns).sum(axis=1)

        # transaction cost on turnover of the strategy-allocation overlay
        turnover = strategy_weights.diff().abs().sum(axis=1).fillna(0.0) / 2.0
        cost = turnover * (self.cost_bps / 10000.0)
        net_returns = gross_returns - cost
        net_returns.name = "regime_switching"

        # equal-weight baseline across the same 3 strategies, static weights
        eq_weights = pd.DataFrame(
            1.0 / len(strategies), index=idx, columns=strategies
        )
        eq_returns = (eq_weights.shift(1).fillna(1.0 / len(strategies)) * strategy_returns).sum(axis=1)
        eq_returns.name = "equal_weight"

        return {
            "regime_switching": net_returns,
            "equal_weight": eq_returns,
            "strategy_weights": strategy_weights,
        }
