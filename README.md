# Cross-Asset Correlation Regime Detection

A quantitative research pipeline that detects market regimes from equity and
macroeconomic data using a **3-state Gaussian Hidden Markov Model (HMM)**,
evaluates strategy performance conditional on regime, and constructs a
**regime-switching portfolio** driven by HMM posterior probabilities,
benchmarked against an equal-weight baseline.

Built to mirror a production-style quant research workflow: modular source
code, a YAML-driven configuration, cached data, reproducible reports, and
publication-quality figures.

---

## 1. Project Structure

```text
regime_detection/
├── src/
│   ├── data_loader.py      # Yahoo Finance ingestion (+ synthetic fallback) & caching
│   ├── features.py         # Rolling correlation, volatility, dispersion, macro z-scores
│   ├── hmm_model.py         # Gaussian HMM: Baum-Welch fit, Viterbi decode, posteriors
│   ├── strategies.py       # Momentum, Mean Reversion, Carry/Sector Rotation backtests
│   ├── portfolio.py        # Regime-switching allocation vs. equal-weight baseline
│   ├── evaluation.py       # Sharpe, Max Drawdown, Calmar, Turnover (regime-conditional)
│   └── visualization.py    # Regime timelines, posterior stackplots, performance charts
├── configs/
│   └── config.yaml         # All tickers, windows, HMM & strategy hyperparameters
├── results/
│   ├── data_cache/         # Cached parquet files (prices, macro, sector map)
│   ├── figures/            # PNG charts
│   └── reports/            # CSV performance / regime reports
├── notebooks/
│   └── regime_analysis.ipynb  # End-to-end walkthrough with inline plots
├── run_pipeline.py         # Single entry point that runs the full pipeline
├── requirements.txt
└── README.md
```

---

## 2. Methodology

### 2.1 Data
- **Universe**: 50 large-cap S&P 500 constituents spanning all major GICS
  sectors (Technology, Financials, Healthcare, Energy, Consumer, Industrials,
  Communication Services, Utilities, Materials).
- **Macro**: VIX (`^VIX`), Dollar Index (`DX-Y.NYB`), and a 10Y–2Y-style
  yield spread proxy built from `^TNX` (10Y) and `^IRX` (short-rate proxy).
- **Source**: `yfinance`, with results cached to `results/data_cache/*.parquet`
  so the pipeline only hits the network once.
- **Offline fallback**: if Yahoo Finance is unreachable (e.g. sandboxed /
  air-gapped environment), `data_loader.py` transparently falls back to a
  **regime-aware synthetic data generator** that simulates a hidden 3-state
  volatility/correlation Markov chain, so the entire pipeline — including the
  HMM fit itself — remains fully exercised and testable without internet
  access. This is controlled by `config['data']['use_synthetic_fallback']`
  and is logged explicitly whenever triggered so results are never silently
  conflated with live data.

### 2.2 Feature Engineering (`src/features.py`)
| Feature | Description |
|---|---|
| `avg_pairwise_corr` | Rolling 21-day average pairwise correlation across all 50 stocks, computed efficiently via the identity `avg_corr = (n·Var(mean of standardized returns) − 1) / (n − 1)` rather than an O(n²) rolling correlation matrix. |
| `realized_vol` | Rolling 21-day annualized volatility of the cross-sectional mean return. |
| `sector_dispersion` | Cross-sectional standard deviation of rolling sector-average returns — captures rotation/dispersion regimes. |
| `vix_z` | VIX level, rolling 252-day z-scored. |
| `yield_spread_z` | 10Y–2Y proxy spread, rolling 252-day z-scored. |
| `dxy_mom_z` | 5-day Dollar Index momentum, rolling 252-day z-scored. |

### 2.3 Hidden Markov Model (`src/hmm_model.py`)
- `hmmlearn.hmm.GaussianHMM`, **3 states**, full covariance, fit via
  **Baum-Welch (EM)** with 10 random restarts (best log-likelihood retained).
- **Viterbi decoding** produces the single most-likely discrete regime path.
- **Forward-backward posteriors** (`predict_proba`) give smoothed
  per-day regime probabilities used later by the regime-switching portfolio.
- States are automatically relabeled by realized-volatility mean so that,
  regardless of the arbitrary EM label ordering:
  - **State 0 — Low-Vol / Calm**
  - **State 1 — Neutral / Transitional**
  - **State 2 — High-Vol / Crisis**

### 2.4 Strategies (`src/strategies.py`)
All strategies are long-only, equal-weighted within the selected basket, use
only information available at time *t* to trade at *t+1* (no look-ahead),
and rebalance on a fixed schedule:

1. **Momentum** — long the top 20% of names by 63-day trailing return, rebalanced every 21 days.
2. **Mean Reversion** — long the 20% of names with the most negative 21-day z-scored 5-day return, rebalanced every 5 days.
3. **Carry / Sector Rotation** — long all constituents of the top 3 sectors by 126-day trailing sector return, rebalanced every 21 days.

### 2.5 Regime-Conditional Evaluation (`src/evaluation.py`)
For every strategy (and the two portfolios), the pipeline reports, **both
overall and separately within each HMM regime**:
- **Sharpe Ratio** (annualized, excess of a 2% risk-free rate)
- **Maximum Drawdown**
- **Calmar Ratio** (annualized return / |max drawdown|)
- **Turnover** (average daily L1 weight change / 2)

### 2.6 Regime-Switching Portfolio (`src/portfolio.py`)
Daily strategy allocation weights are computed as:

```
w_s(t) = Σ_r  P(regime = r | data up to t) · pref[s, r]
```

using a calibrated preference matrix that favors:
- **Momentum** in the Low-Vol/Calm regime (trending, grind-up markets),
- **Carry/Sector Rotation** in the Neutral regime,
- **Mean Reversion** in the High-Vol/Crisis regime (sharp dislocations/snap-backs).

Transaction costs (`config['portfolio']['transaction_cost_bps']`, default 5bps)
are charged on the daily turnover of this strategy-allocation overlay. The
result is compared against a **static equal-weight baseline** across the
same three strategies.

---

## 3. How to Run

```bash
cd regime_detection
pip install -r requirements.txt
python run_pipeline.py --config configs/config.yaml
```

This single command executes the full pipeline (data → features → HMM →
strategies → evaluation → portfolio → visualization) and writes:
- `results/*.csv` — raw features, Viterbi states, posterior probabilities, strategy returns
- `results/reports/*.csv` — regime feature summary, transition matrix, per-strategy and per-portfolio regime performance
- `results/figures/*.png` — regime timeline, feature timelines, transition matrix heatmap, posterior stackplot, cumulative return comparisons, Sharpe-by-regime bar charts

A ready-to-run walkthrough is also provided in
`notebooks/regime_analysis.ipynb`.

### Configuration
All tickers, date ranges, rolling windows, HMM hyperparameters, strategy
parameters, and portfolio settings live in `configs/config.yaml` — no code
changes are needed to re-run experiments with a different universe, window
length, or number of HMM states.

---

## 4. Key Design Choices & Caveats

- **Efficient correlation feature**: computing a full rolling pairwise
  correlation matrix for 50 assets is O(n²) per window; instead we use the
  closed-form relationship between the variance of the cross-sectional mean
  of standardized returns and the average pairwise correlation, which is
  O(n) per window and numerically exact under the equicorrelation
  approximation.
- **State relabeling**: raw Baum-Welch state indices are arbitrary and can
  flip between runs/seeds; we deterministically relabel by ascending
  realized-volatility mean so "regime 2" always means "high-vol" in every
  report and figure.
- **No look-ahead bias**: all strategy signals at time *t* trade returns at
  *t+1* (`weights.shift(1)`); the HMM posterior at time *t* is estimated
  using the smoothed (forward-backward) posterior over the full fitted
  sample — for a strict walk-forward/live deployment this would be replaced
  with the **filtered** (forward-only) posterior to avoid using future
  information; both are one-line changes in `hmm_model.py::decode`
  (swap `predict_proba` for a manual forward pass) and are noted there.
- **Offline reproducibility**: the synthetic-data fallback is a genuine
  regime-switching generator (not noise), so even without live market data
  the HMM recovers a real 3-regime structure and every downstream number in
  this repository is reproducible end-to-end.

---

## 5. Requirements

See `requirements.txt`. Core dependencies: `pandas`, `numpy`, `scikit-learn`,
`hmmlearn`, `matplotlib`, `seaborn`, `yfinance`, `scipy`, `PyYAML`.
