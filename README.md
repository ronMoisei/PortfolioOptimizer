# Graph & ML Portfolio Optimizer (`S&P 500`)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e.svg)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-SLSQP%20%26%20HRP-8CAAE6.svg)](https://scipy.org/)
[![NetworkX](https://img.shields.io/badge/NetworkX-Graphs-2C5F2D.svg)](https://networkx.org/)

An end-to-end **quantitative portfolio optimization and lightweight machine learning** pipeline built on 5 years of S&P 500 daily price/volume data (`all_stocks_5yr.csv`) and corporate credit ratings with financial ratios (`corporateCreditRatingWithFinancialRatios.csv`).

> **Thesis Preservation:** Originally developed as a B.Sc. thesis at **Politecnico di Torino** (preserved untouched at git tag [`v1.0-thesis`](../../releases/tag/v1.0-thesis)), then refactored to fix selection/optimization bugs and extended with **Ledoit-Wolf shrinkage**, **Hierarchical Risk Parity (HRP)**, **walk-forward ML return forecasting**, **GroupKFold credit-rating ML**, and **strictly causal backtesting**.

---

## Engineering Upgrades (`v1.0-thesis` → Current)

| Area | Original Thesis (`v1.0-thesis`) | Upgraded ML & Quant Engine |
| :--- | :--- | :--- |
| **Covariance & Risk** | Sample covariance with fixed $\lambda=0.1$ diagonal shrinkage | Analytical **Ledoit-Wolf shrinkage** (`sklearn.covariance.LedoitWolf`) |
| **Asset Selection** | Exhaustive DFS (hangs for $K \ge 10$), unscaled $\mu$, partial-subset unrated bug | Cross-sectionally standardized objective, exact final-$K$ constraints, **Greedy + 1-Swap Local Search** ($<0.1\text{ s}$ for $K=20$) |
| **Portfolio Allocation** | Unconstrained inverse-covariance weights with post-hoc clipping | **Constrained SLSQP Mean-Variance / Min-Vol** + **Hierarchical Risk Parity (HRP)** |
| **Machine Learning** | None (in-sample historical mean only) | **Walk-forward Ridge & HistGBM** cross-sectional return forecasters + **RandomForest** credit-rating model (`GroupKFold` by `Ticker`) |
| **Validation** | Single in-sample snapshot | **Causal 2014–2018 quarterly walk-forward backtest** (10 bps one-way turnover cost, zero look-ahead) |

---

## Out-of-Sample Walk-Forward Backtest (2014–2018, $K=20$, 10 bps TC)

Rebalanced every `63` trading days with a `252`-day trailing estimation window and strictly causal credit-rating cutoffs (`Rating Date <= rebalance_date`) and ML training windows (`target_date <= rebalance_date`). Full results in [`results/backtest_summary.csv`](results/backtest_summary.csv).

| Strategy | CAGR | Ann. Vol | Sharpe | Sortino | Max Drawdown | Calmar | Avg. Turnover | Final Value (`$10k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Equal-Weight S&P 500` (Benchmark) | `11.14%` | `12.60%` | `0.884` | `0.831` | `-16.29%` | `0.684` | `10.05%` | `$15,247` |
| `Thesis Baseline (Hist + Diag + MV)` | `3.85%` | `17.81%` | `0.216` | `0.198` | `-24.66%` | `0.156` | `54.54%` | `$11,630` |
| `Graph + Ledoit-Wolf + MinVol` | `7.24%` | `12.65%` | `0.572` | `0.540` | `-18.34%` | `0.395` | `51.44%` | `$13,219` |
| `Graph + Ledoit-Wolf + HRP` | `7.96%` | **`12.57%`** | `0.634` | `0.596` | `-15.28%` | `0.521` | `53.01%` | `$13,578` |
| **`ML Ridge + Ledoit-Wolf + MV`** | **`10.38%`** | `14.55%` | **`0.713`** | **`0.647`** | **`-15.01%`** | **`0.691`** | `74.93%` | **`$14,831`** |
| `ML GBM + Ledoit-Wolf + MV` | `3.46%` | `15.61%` | `0.222` | `0.209` | `-28.88%` | `0.120` | `79.75%` | `$11,456` |

- **Key Takeaways:** Replacing the thesis baseline's sample mean + diagonal shrinkage with **regularized Ridge return forecasting + Ledoit-Wolf + constrained SLSQP MV** improved net Sharpe from **`0.216` → `0.713`** (and cut Max Drawdown from `-24.66%` → `-15.01%`). **Graph + Ledoit-Wolf + HRP** achieved the lowest volatility (`12.57%`) and tightest risk control without relying on return forecasts, while unregularized **HistGBM** overfit short-horizon cross-sectional return noise (`Sharpe 0.222`).

| Walk-Forward Equity Curves & Drawdown | Out-of-Sample Risk vs. Return |
| :---: | :---: |
| ![Equity Curves](assets/backtest_equity_curves.png) | ![Risk Return Frontier](assets/risk_return_frontier.png) |

---

## ML Credit-Rating Evaluation (`GroupKFold` by Ticker)

Evaluated on `corporateCreditRatingWithFinancialRatios.csv` using 5-fold `GroupKFold` grouped by `Ticker` so no company appears in both train and validation folds ([`results/credit_rating_cv.csv`](results/credit_rating_cv.csv)).

| Task | Model | Primary Metric | Secondary Metric |
| :--- | :--- | :---: | :---: |
| **Credit Score Regression (`1–22`)** | `Ridge Regression` | `MAE = 2.98 notches` | `R² = -6.88` *(ratio outliers)* |
| **Credit Score Regression (`1–22`)** | **`RandomForestRegressor`** | **`MAE = 2.31 notches`** | **`R² = 0.382`** |
| **Investment Grade vs. High Yield** | **`RandomForestClassifier`** | **`ROC-AUC = 0.817`** | **`Acc = 77.7%` · `F1 = 0.835`** |

Top predictive financial ratios: `Pre-Tax Profit Margin` (`21.2%`), `Long-term Debt / Capital` (`18.3%`), `ROI - Return On Investment` (`13.2%`), `Current Ratio` (`8.7%`).

| Correlation Network & Selection | ML Diagnostics (Credit RF & Walk-Forward IC) |
| :---: | :---: |
| ![Correlation Network](assets/correlation_network.png) | ![ML Diagnostics](assets/ml_diagnostics.png) |

---

## Quickstart

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt

# Run unit tests
python -m unittest discover -s tests -v

# Run walk-forward backtest, credit ML evaluation, and generate plots
python main.py backtest --k 20 --rebalance-days 63 --tc-bps 10
python main.py credit-eval
python plot_results.py

# Optimize a portfolio on the latest snapshot
python main.py optimize --profile balanced --method hrp --k 20
```

## Repository Structure
```text
.
├── assets/                 # Backtest, frontier, network, and ML diagnostic plots
├── database/               # Causal DAO + S&P 500 & corporate credit rating CSVs
├── model/
│   ├── backtest.py         # Strictly causal walk-forward quarterly backtester
│   ├── graph_builder.py    # Vectorized k-NN correlation graphs & community analysis
│   ├── ml_models.py        # Walk-forward ReturnForecaster & GroupKFold CreditRatingModel
│   ├── portfolio_model.py  # End-to-end orchestrator & risk profiles
│   ├── portfolio_weights.py# Equal-Weight, Min-Vol, SLSQP Mean-Variance, and HRP
│   ├── risk_estimator.py   # Log-returns, winsorization, and Ledoit-Wolf shrinkage
│   ├── selector.py         # Normalized multi-objective Greedy + 1-Swap selector
│   └── stock.py            # Asset dataclass
├── results/                # Backtest & ML evaluation CSVs
├── tests/                  # Unit tests (unittest)
├── main.py                 # CLI entrypoint (optimize, backtest, credit-eval)
├── plot_results.py         # Generates all figures in assets/
└── requirements.txt
```
