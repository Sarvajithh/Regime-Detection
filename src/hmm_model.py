"""
hmm_model.py
============
3-state Gaussian Hidden Markov Model for market regime detection.

- Fit via Baum-Welch (EM) using `hmmlearn.hmm.GaussianHMM`.
- Multiple random restarts, keeping the best log-likelihood fit.
- Viterbi decoding for the most likely discrete regime path.
- Posterior (smoothed) state probabilities for the regime-switching
  portfolio construction.
- Regimes are automatically relabeled by realized volatility so that
  state 0 = "Low Vol / Calm", 1 = "Neutral", 2 = "High Vol / Crisis",
  which makes downstream reporting interpretable regardless of the raw
  (arbitrary) label ordering returned by the EM fit.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

REGIME_NAMES = {0: "Low-Vol / Calm", 1: "Neutral / Transitional", 2: "High-Vol / Crisis"}


class RegimeHMM:
    def __init__(self, config: dict):
        self.config = config
        self.hcfg = config["hmm"]
        self.n_states = self.hcfg["n_states"]
        self.feature_columns = self.hcfg["feature_columns"]
        self.scaler = StandardScaler()
        self.model: GaussianHMM | None = None
        self.label_map: dict[int, int] = {}

    # ------------------------------------------------------------------
    def fit(self, features: pd.DataFrame) -> "RegimeHMM":
        X = features[self.feature_columns].values
        X_scaled = self.scaler.fit_transform(X)

        best_model = None
        best_ll = -np.inf
        base_seed = self.hcfg.get("random_state", 42)

        for i in range(self.hcfg.get("n_init", 10)):
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.hcfg.get("covariance_type", "full"),
                n_iter=self.hcfg.get("n_iter", 500),
                tol=self.hcfg.get("tol", 1e-4),
                random_state=base_seed + i,
                init_params="stmc",
            )
            try:
                model.fit(X_scaled)
                ll = model.score(X_scaled)
            except Exception as exc:  # noqa: BLE001
                logger.warning("HMM init %d failed to converge cleanly (%s); skipping.", i, exc)
                continue
            if ll > best_ll:
                best_ll = ll
                best_model = model

        if best_model is None:
            raise RuntimeError("All HMM initializations failed to fit.")

        self.model = best_model
        logger.info("Best HMM log-likelihood: %.3f", best_ll)

        # Relabel states by realized-vol feature mean so labels are interpretable
        vol_idx = self.feature_columns.index("realized_vol")
        means = self.model.means_[:, vol_idx]
        order = np.argsort(means)  # ascending vol
        self.label_map = {orig: new for new, orig in enumerate(order)}

        return self

    # ------------------------------------------------------------------
    def decode(self, features: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Returns
        -------
        viterbi_states : pd.Series of relabeled most-likely state per day
        posteriors      : pd.DataFrame of relabeled smoothed posterior probs (columns 0..n-1)
        """
        if self.model is None:
            raise RuntimeError("Model must be fit before decoding.")

        X = features[self.feature_columns].values
        X_scaled = self.scaler.transform(X)

        _, raw_states = self.model.decode(X_scaled, algorithm="viterbi")
        raw_posteriors = self.model.predict_proba(X_scaled)

        states = pd.Series(
            [self.label_map[s] for s in raw_states], index=features.index, name="regime"
        )

        # reorder posterior columns according to label_map
        n = self.n_states
        reordered = np.zeros_like(raw_posteriors)
        for orig, new in self.label_map.items():
            reordered[:, new] = raw_posteriors[:, orig]
        posteriors = pd.DataFrame(
            reordered, index=features.index, columns=[f"P(state_{i})" for i in range(n)]
        )
        return states, posteriors

    # ------------------------------------------------------------------
    def regime_summary(self, features: pd.DataFrame, states: pd.Series) -> pd.DataFrame:
        df = features.copy()
        df["regime"] = states
        summary = df.groupby("regime")[self.feature_columns].mean()
        summary["n_days"] = df.groupby("regime").size()
        summary["pct_time"] = (summary["n_days"] / len(df) * 100).round(2)
        summary.index = [REGIME_NAMES.get(i, f"State {i}") for i in summary.index]
        return summary

    # ------------------------------------------------------------------
    def transition_matrix(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model must be fit first.")
        n = self.n_states
        raw = self.model.transmat_
        reordered = np.zeros_like(raw)
        for orig_i, new_i in self.label_map.items():
            for orig_j, new_j in self.label_map.items():
                reordered[new_i, new_j] = raw[orig_i, orig_j]
        names = [REGIME_NAMES.get(i, f"State {i}") for i in range(n)]
        return pd.DataFrame(reordered, index=names, columns=names)
