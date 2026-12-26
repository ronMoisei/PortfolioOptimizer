from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from database.dao import DAO
from model.graph_builder import GraphBuilder
from model.ml_models import RETURN_FEATURE_COLS, ReturnForecaster
from model.portfolio_model import PROFILE_CONFIGS
from model.portfolio_weights import PortfolioWeights
from model.risk_estimator import RiskEstimator
from model.selector import PortfolioSelector


STRATEGY_ORDER: List[str] = [
    "Equal-Weight S&P 500",
    "Thesis Baseline (Hist + Diag + MV)",
    "Graph + Ledoit-Wolf + MinVol",
    "Graph + Ledoit-Wolf + HRP",
    "ML Ridge + Ledoit-Wolf + MV",
    "ML GBM + Ledoit-Wolf + MV",
]


def _compute_metrics(daily_returns: pd.Series, turnovers: List[float], tc_bps: float) -> Dict[str, float]:
    r = daily_returns.dropna().astype(float)
    n_days = len(r)
    wealth = (1.0 + r).cumprod()
    final_val = float(wealth.iloc[-1]) * 10000.0
    cagr = float((wealth.iloc[-1] ** (252.0 / max(n_days, 1))) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(252.0))
    sharpe = float(cagr / ann_vol) if ann_vol > 1e-12 else 0.0

    downside = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0)) if len(downside) > 0 else 1e-12
    sortino = float(cagr / down_std) if down_std > 1e-12 else 0.0

    running_max = wealth.cummax()
    dd = wealth / running_max - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    avg_to = float(np.mean(turnovers)) if turnovers else 0.0

    return {
        "CAGR": cagr,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max_Drawdown": max_dd,
        "Calmar": calmar,
        "Avg_Turnover": avg_to,
        "Final_Value_10k": final_val,
    }


def _select_and_weight(
    tickers_pool: List[str],
    rho: pd.DataFrame,
    Sigma_sh: pd.DataFrame,
    mu: pd.Series,
    stocks: Dict,
    params: Dict,
    weights_mode: str,
) -> Dict[str, float]:
    universe = PortfolioSelector.build_selector_universe(
        base_universe=tickers_pool,
        K=int(params["K"]),
        mu=mu,
        Sigma_sh=Sigma_sh,
        stocks=stocks,
    )
    rating_scores = {t: (stocks[t].rating_score if t in stocks else None) for t in universe}
    sectors = {t: (stocks[t].sector if t in stocks else None) for t in universe}
    has_rating = {t: (rating_scores[t] is not None) for t in universe}
    mu_dict = {t: float(mu.loc[t]) if t in mu.index else 0.0 for t in universe}

    candidati = PortfolioSelector.sort_candidates(universe, rating_scores, has_rating, mu_dict)
    selector = PortfolioSelector(
        rho=rho.loc[universe, universe],
        rating_scores=rating_scores,
        sectors=sectors,
        has_rating=has_rating,
        mu=mu_dict,
        params=params,
    )
    subset, _ = selector.select(candidati, method="fast")
    if not subset:
        subset = universe[: int(params["K"])]

    return PortfolioWeights.compute(
        tickers=subset,
        mode=weights_mode,
        mu=mu,
        Sigma_sh=Sigma_sh,
        risk_aversion=float(params["mv_risk_aversion"]),
    )


def run_walk_forward_backtest(
    dao: Optional[DAO] = None,
    k: int = 20,
    lookback_days: int = 252,
    rebalance_days: int = 63,
    tc_bps: float = 10.0,
    results_dir: str = "results",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run strictly causal walk-forward quarterly backtest across 6 strategies."""
    os.makedirs(results_dir, exist_ok=True)
    dao = dao if dao is not None else DAO()
    prices_df = dao.get_prices_df()
    volumes_df = dao.get_volumes_df()
    simple_rets = prices_df.pct_change(fill_method=None).fillna(0.0)
    log_rets = RiskEstimator.compute_returns(prices_df)
    dates = prices_df.index

    # Precompute causal feature panel once; filtered strictly by target_date <= rebalance_date
    panel = ReturnForecaster.build_feature_panel(
        prices_df,
        volumes_df=volumes_df,
        horizon_days=rebalance_days,
        step_days=21,
    )

    params = dict(PROFILE_CONFIGS["balanced"])
    params["K"] = int(k)
    tc_rate = float(tc_bps) / 10000.0

    rebal_indices = list(range(lookback_days, len(dates) - 5, rebalance_days))
    strategy_daily_rets: Dict[str, List[float]] = {name: [] for name in STRATEGY_ORDER}
    strategy_dates: List[pd.Timestamp] = []
    prev_weights: Dict[str, Dict[str, float]] = {name: {} for name in STRATEGY_ORDER}
    turnovers: Dict[str, List[float]] = {name: [] for name in STRATEGY_ORDER}
    ic_rows: List[Dict[str, object]] = []

    for period_i, idx in enumerate(rebal_indices):
        rebal_date = dates[idx]
        next_idx = rebal_indices[period_i + 1] if (period_i + 1) < len(rebal_indices) else len(dates)

        # Causal universe & ratings as of rebalance_date
        stocks = dao.build_stock_dict(as_of_date=rebal_date, attach_prices=False)
        R_win = log_rets.iloc[idx - lookback_days : idx + 1]
        R_win_w = RiskEstimator.winsorize(R_win, 0.01, 0.99)

        rho_diag, Sigma_diag, mu_hist = RiskEstimator.estimate_corr_cov_mu(
            R_win_w, shrink_lambda=0.1, min_non_na_ratio=0.9, shrink_method="diagonal"
        )
        rho_lw, Sigma_lw, _ = RiskEstimator.estimate_corr_cov_mu(
            R_win_w, min_non_na_ratio=0.9, shrink_method="ledoit_wolf"
        )

        eligible = [t for t in rho_lw.columns if pd.notna(prices_df.iloc[idx][t])]
        rho_lw = rho_lw.loc[eligible, eligible]
        Sigma_lw = Sigma_lw.loc[eligible, eligible]
        rho_diag = rho_diag.loc[eligible, eligible]
        Sigma_diag = Sigma_diag.loc[eligible, eligible]
        mu_hist = mu_hist.loc[eligible]

        # Graph-filtered pool (low centrality nodes)
        _, adj_lw, _ = GraphBuilder.build_filtered_graph(rho_lw, tau=0.30, k=10, signed=False)
        strength = adj_lw.sum(axis=1).sort_values(ascending=True)
        graph_pool = list(strength.index[: min(140, len(strength))])

        # Walk-forward ML return forecasts (strictly causal: target_date <= rebal_date)
        feats_today = ReturnForecaster.compute_features_at_date(prices_df, volumes_df, idx)
        feats_today = feats_today.reindex(eligible).dropna(subset=RETURN_FEATURE_COLS)
        train_slice = panel[panel["target_date"] <= rebal_date]

        if len(train_slice) >= 200 and not feats_today.empty:
            ridge_m = ReturnForecaster(model_type="ridge").fit(train_slice)
            gbm_m = ReturnForecaster(model_type="gbm").fit(train_slice)
            mu_ridge = ridge_m.predict_daily_mu(feats_today, horizon_days=rebalance_days).reindex(eligible).fillna(0.0)
            mu_gbm = gbm_m.predict_daily_mu(feats_today, horizon_days=rebalance_days).reindex(eligible).fillna(0.0)

            # Evaluate out-of-sample Rank IC on next period return
            if next_idx - 1 > idx:
                fwd_r = (prices_df.iloc[next_idx - 1][feats_today.index] / prices_df.iloc[idx][feats_today.index]) - 1.0
                valid_ic = fwd_r.dropna()
                if len(valid_ic) >= 10:
                    ic_r = float(spearmanr(mu_ridge.loc[valid_ic.index], valid_ic).statistic)
                    ic_g = float(spearmanr(mu_gbm.loc[valid_ic.index], valid_ic).statistic)
                    ic_rows.append(
                        {
                            "Rebalance_Date": rebal_date.strftime("%Y-%m-%d"),
                            "Train_Samples": len(train_slice),
                            "Ridge_Rank_IC": 0.0 if np.isnan(ic_r) else ic_r,
                            "GBM_Rank_IC": 0.0 if np.isnan(ic_g) else ic_g,
                        }
                    )
        else:
            mu_ridge = mu_hist.copy()
            mu_gbm = mu_hist.copy()

        target_weights: Dict[str, Dict[str, float]] = {
            "Equal-Weight S&P 500": PortfolioWeights.compute(eligible, mode="eq"),
            "Thesis Baseline (Hist + Diag + MV)": _select_and_weight(
                graph_pool, rho_diag, Sigma_diag, mu_hist, stocks, params, "mv"
            ),
            "Graph + Ledoit-Wolf + MinVol": _select_and_weight(
                graph_pool, rho_lw, Sigma_lw, mu_hist, stocks, params, "min_vol"
            ),
            "Graph + Ledoit-Wolf + HRP": _select_and_weight(
                graph_pool, rho_lw, Sigma_lw, mu_hist, stocks, params, "hrp"
            ),
            "ML Ridge + Ledoit-Wolf + MV": _select_and_weight(
                graph_pool, rho_lw, Sigma_lw, mu_ridge, stocks, params, "mv"
            ),
            "ML GBM + Ledoit-Wolf + MV": _select_and_weight(
                graph_pool, rho_lw, Sigma_lw, mu_gbm, stocks, params, "mv"
            ),
        }

        # Step daily returns from idx + 1 to next_idx (inclusive of next rebalance close)
        end_slice = min(next_idx + 1, len(dates))
        for day_i in range(idx + 1, end_slice):
            day_date = dates[day_i]
            strategy_dates.append(day_date)
            day_ret_vec = simple_rets.iloc[day_i]

            for name in STRATEGY_ORDER:
                if day_i == idx + 1:
                    new_w = target_weights[name]
                    old_w = prev_weights[name]
                    all_t = set(new_w) | set(old_w)
                    one_way_to = 0.5 * sum(abs(new_w.get(t, 0.0) - old_w.get(t, 0.0)) for t in all_t)
                    if not old_w:
                        one_way_to = 1.0
                    turnovers[name].append(one_way_to)
                    cost = tc_rate * one_way_to
                    curr_w = dict(new_w)
                else:
                    cost = 0.0
                    curr_w = prev_weights[name]

                port_r = sum(w * float(day_ret_vec.get(t, 0.0)) for t, w in curr_w.items()) - cost
                strategy_daily_rets[name].append(port_r)

                # Drift weights by daily asset returns
                gross = 1.0 + port_r + cost
                if gross > 1e-9:
                    drifted = {
                        t: w * (1.0 + float(day_ret_vec.get(t, 0.0))) / gross
                        for t, w in curr_w.items()
                    }
                else:
                    drifted = curr_w
                prev_weights[name] = drifted

    rets_df = pd.DataFrame(strategy_daily_rets, index=pd.DatetimeIndex(strategy_dates, name="Date"))
    equity_df = (1.0 + rets_df).cumprod() * 10000.0

    summary_rows = []
    for name in STRATEGY_ORDER:
        m = _compute_metrics(rets_df[name], turnovers[name], tc_bps)
        m["Strategy"] = name
        summary_rows.append(m)

    summary_df = pd.DataFrame(summary_rows)[
        ["Strategy", "CAGR", "Ann_Vol", "Sharpe", "Sortino", "Max_Drawdown", "Calmar", "Avg_Turnover", "Final_Value_10k"]
    ]
    ic_df = pd.DataFrame(ic_rows)

    summary_df.to_csv(os.path.join(results_dir, "backtest_summary.csv"), index=False)
    equity_df.to_csv(os.path.join(results_dir, "backtest_equity_curves.csv"))
    ic_df.to_csv(os.path.join(results_dir, "ml_return_ic.csv"), index=False)
    return summary_df, equity_df, ic_df
