"""
visualization.py
=================
Plotting utilities for:
  - Market price series with regime shading overlay
  - Feature timelines colored by regime
  - Cumulative return comparison plots (regime-switching vs equal-weight)
  - Regime-conditional performance bar charts
  - HMM transition matrix heatmap
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REGIME_COLORS = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}
REGIME_LABELS = {0: "Low-Vol / Calm", 1: "Neutral", 2: "High-Vol / Crisis"}


class Visualizer:
    def __init__(self, output_dir: str = "results/figures"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_style("whitegrid")

    # ------------------------------------------------------------------
    def plot_regime_timeline(self, price_index: pd.Series, states: pd.Series, title: str, filename: str):
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(price_index.index, price_index.values, color="black", linewidth=1.0, label="Market Index (avg)")

        self._shade_regimes(ax, states)

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("Price Level")
        handles = [plt.Line2D([0], [0], color="black", lw=1.5, label="Market Index (avg)")]
        for r, c in REGIME_COLORS.items():
            handles.append(plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.25, label=REGIME_LABELS[r]))
        ax.legend(handles=handles, loc="upper left", fontsize=9)
        fig.tight_layout()
        self._save(fig, filename)

    def _shade_regimes(self, ax, states: pd.Series):
        states = states.dropna()
        if states.empty:
            return
        prev_state = states.iloc[0]
        start = states.index[0]
        for date, s in states.items():
            if s != prev_state:
                ax.axvspan(start, date, color=REGIME_COLORS.get(prev_state, "gray"), alpha=0.15)
                start = date
                prev_state = s
        ax.axvspan(start, states.index[-1], color=REGIME_COLORS.get(prev_state, "gray"), alpha=0.15)

    # ------------------------------------------------------------------
    def plot_feature_timeline(self, features: pd.DataFrame, states: pd.Series, filename: str):
        cols = features.columns.tolist()
        fig, axes = plt.subplots(len(cols), 1, figsize=(14, 2.2 * len(cols)), sharex=True)
        if len(cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols):
            ax.plot(features.index, features[col], color="navy", linewidth=0.8)
            self._shade_regimes(ax, states)
            ax.set_ylabel(col, fontsize=8)
        axes[-1].set_xlabel("Date")
        fig.suptitle("Feature Timelines by Regime", fontsize=13, fontweight="bold")
        fig.tight_layout()
        self._save(fig, filename)

    # ------------------------------------------------------------------
    def plot_cumulative_returns(self, returns_dict: Dict[str, pd.Series], title: str, filename: str):
        fig, ax = plt.subplots(figsize=(12, 5))
        for name, ret in returns_dict.items():
            cum = (1 + ret.fillna(0)).cumprod()
            ax.plot(cum.index, cum.values, label=name, linewidth=1.4)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("Cumulative Growth of $1")
        ax.legend(loc="upper left", fontsize=9)
        fig.tight_layout()
        self._save(fig, filename)

    # ------------------------------------------------------------------
    def plot_regime_performance_bars(self, summary_df: pd.DataFrame, metric: str, filename: str):
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = [REGIME_COLORS.get(i, "#3498db") for i in range(len(summary_df) - 1)] + ["#7f8c8d"]
        summary_df[metric].plot(kind="bar", ax=ax, color=colors[: len(summary_df)])
        ax.set_title(f"{metric} by Regime", fontsize=13, fontweight="bold")
        ax.set_ylabel(metric)
        ax.axhline(0, color="black", linewidth=0.8)
        plt.xticks(rotation=25, ha="right")
        fig.tight_layout()
        self._save(fig, filename)

    # ------------------------------------------------------------------
    def plot_transition_matrix(self, trans_df: pd.DataFrame, filename: str):
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(trans_df, annot=True, fmt=".3f", cmap="Blues", ax=ax, cbar=True)
        ax.set_title("HMM State Transition Matrix", fontsize=12, fontweight="bold")
        fig.tight_layout()
        self._save(fig, filename)

    # ------------------------------------------------------------------
    def plot_posterior_probabilities(self, posteriors: pd.DataFrame, filename: str):
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.stackplot(
            posteriors.index,
            [posteriors[c] for c in posteriors.columns],
            labels=[REGIME_LABELS.get(i, c) for i, c in enumerate(posteriors.columns)],
            colors=[REGIME_COLORS.get(i, "#999") for i in range(len(posteriors.columns))],
            alpha=0.8,
        )
        ax.set_ylim(0, 1)
        ax.set_title("HMM Posterior Regime Probabilities", fontsize=13, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8, ncol=3)
        fig.tight_layout()
        self._save(fig, filename)

    # ------------------------------------------------------------------
    def _save(self, fig, filename: str):
        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=150)
        plt.close(fig)
