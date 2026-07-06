#!/usr/bin/env python
"""
run_pipeline.py
================
End-to-end entry point for the Cross-Asset Correlation Regime Detection
project. Executes:

  1. Data loading (equities, macro, sectors)
  2. Feature engineering
  3. HMM fitting (Baum-Welch) + Viterbi decoding + posterior probabilities
  4. Strategy backtests (momentum, mean reversion, carry/sector rotation)
  5. Regime-conditional performance evaluation
  6. Regime-switching portfolio construction vs. equal-weight baseline
  7. Visualization + report generation

Usage
-----
    python run_pipeline.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.features import FeatureEngineer
from src.hmm_model import RegimeHMM, REGIME_NAMES
from src.strategies import StrategyEngine
from src.evaluation import PerformanceEvaluator
from src.portfolio import RegimeSwitchingPortfolio
from src.visualization import Visualizer

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_pipeline")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(config_path: str):
    config = load_config(config_path)
    results_dir = config["output"]["results_dir"]
    figures_dir = config["output"]["figures_dir"]
    reports_dir = config["output"]["reports_dir"]
    for d in [results_dir, figures_dir, reports_dir]:
        os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    logger.info("=== STEP 1: Loading data ===")
    loader = DataLoader(config)
    prices, macro, sectors = loader.load_all()
    logger.info("Loaded prices: %s | macro: %s | sectors: %d tickers", prices.shape, macro.shape, len(sectors))

    # ------------------------------------------------------------------
    # 2. Features
    # ------------------------------------------------------------------
    logger.info("=== STEP 2: Feature engineering ===")
    fe = FeatureEngineer(config)
    features = fe.build_features(prices, macro, sectors)
    logger.info("Feature matrix shape: %s (cols: %s)", features.shape, list(features.columns))
    features.to_csv(os.path.join(results_dir, "features.csv"))

    # ------------------------------------------------------------------
    # 3. HMM
    # ------------------------------------------------------------------
    logger.info("=== STEP 3: Fitting Gaussian HMM (Baum-Welch) ===")
    hmm = RegimeHMM(config)
    hmm.fit(features)
    states, posteriors = hmm.decode(features)
    trans_df = hmm.transition_matrix()
    regime_summary = hmm.regime_summary(features, states)

    states.to_csv(os.path.join(results_dir, "viterbi_states.csv"))
    posteriors.to_csv(os.path.join(results_dir, "posterior_probabilities.csv"))
    trans_df.to_csv(os.path.join(reports_dir, "transition_matrix.csv"))
    regime_summary.to_csv(os.path.join(reports_dir, "regime_feature_summary.csv"))

    logger.info("\nRegime feature summary:\n%s", regime_summary.to_string())
    logger.info("\nTransition matrix:\n%s", trans_df.to_string())

    # ------------------------------------------------------------------
    # 4. Strategies
    # ------------------------------------------------------------------
    logger.info("=== STEP 4: Running strategy backtests ===")
    strat_engine = StrategyEngine(config, sectors)
    strat_results = strat_engine.run_all(prices)

    strategy_returns = pd.DataFrame({name: ret for name, (ret, _) in strat_results.items()})
    strategy_returns = strategy_returns.reindex(features.index).dropna(how="all")
    strategy_returns.to_csv(os.path.join(results_dir, "strategy_returns.csv"))

    # ------------------------------------------------------------------
    # 5. Regime-conditional evaluation
    # ------------------------------------------------------------------
    logger.info("=== STEP 5: Regime-conditional performance evaluation ===")
    evaluator = PerformanceEvaluator(config)
    all_reports = {}
    for name, (ret, w) in strat_results.items():
        ret_aligned = ret.reindex(features.index)
        w_aligned = w.reindex(features.index)
        report = evaluator.regime_conditional_summary(ret_aligned, states, w_aligned, REGIME_NAMES)
        all_reports[name] = report
        report.to_csv(os.path.join(reports_dir, f"{name}_regime_performance.csv"))
        logger.info("\n%s performance by regime:\n%s", name, report.to_string())

    # ------------------------------------------------------------------
    # 6. Regime-switching portfolio
    # ------------------------------------------------------------------
    logger.info("=== STEP 6: Building regime-switching portfolio ===")
    rs_portfolio = RegimeSwitchingPortfolio(config)
    port_results = rs_portfolio.build(strategy_returns.dropna(), posteriors)

    rs_returns = port_results["regime_switching"]
    eq_returns = port_results["equal_weight"]
    strat_weights = port_results["strategy_weights"]

    portfolio_comparison = pd.DataFrame(
        {
            "Regime-Switching": evaluator.summarize(rs_returns),
            "Equal-Weight Baseline": evaluator.summarize(eq_returns),
        }
    ).T
    portfolio_comparison.to_csv(os.path.join(reports_dir, "portfolio_comparison.csv"))
    logger.info("\nPortfolio comparison (Regime-Switching vs Equal-Weight):\n%s", portfolio_comparison.to_string())

    rs_regime_perf = evaluator.regime_conditional_summary(rs_returns, states, strat_weights, REGIME_NAMES)
    rs_regime_perf.to_csv(os.path.join(reports_dir, "regime_switching_portfolio_by_regime.csv"))

    # ------------------------------------------------------------------
    # 7. Visualization
    # ------------------------------------------------------------------
    logger.info("=== STEP 7: Generating visualizations ===")
    viz = Visualizer(figures_dir)

    market_index = prices.mean(axis=1).reindex(features.index)
    viz.plot_regime_timeline(market_index, states, "Market Regimes on Equal-Weight Price Index", "regime_timeline.png")
    viz.plot_feature_timeline(features, states, "feature_timeline.png")
    viz.plot_transition_matrix(trans_df, "transition_matrix.png")
    viz.plot_posterior_probabilities(posteriors, "posterior_probabilities.png")

    viz.plot_cumulative_returns(
        {name: ret for name, (ret, _) in strat_results.items()},
        "Strategy Cumulative Returns",
        "strategy_cumulative_returns.png",
    )
    viz.plot_cumulative_returns(
        {"Regime-Switching": rs_returns, "Equal-Weight Baseline": eq_returns},
        "Regime-Switching Portfolio vs. Equal-Weight Baseline",
        "portfolio_comparison.png",
    )

    for name, report in all_reports.items():
        viz.plot_regime_performance_bars(report, "Sharpe", f"{name}_sharpe_by_regime.png")

    logger.info("=== PIPELINE COMPLETE ===")
    logger.info("Results saved to: %s", os.path.abspath(results_dir))
    logger.info("Reports saved to: %s", os.path.abspath(reports_dir))
    logger.info("Figures saved to: %s", os.path.abspath(figures_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the regime detection pipeline.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config file.")
    args = parser.parse_args()
    main(args.config)
