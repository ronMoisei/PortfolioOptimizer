from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

import networkx as nx
import pandas as pd

from database.dao import DAO
from model.graph_builder import GraphBuilder
from model.ml_models import ReturnForecaster
from model.portfolio_weights import PortfolioWeights
from model.risk_estimator import RiskEstimator
from model.selector import PortfolioSelector
from model.stock import Stock


PROFILE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "conservative": {
        "K": 30,
        "rating_min": 15.0,
        "max_unrated_share": 0.0,
        "max_share_per_sector": 0.30,
        "rho_pair_max": 0.75,
        "alpha": 2.0,
        "beta": 1.5,
        "gamma": 1.0,
        "delta": 0.2,
        "mv_risk_aversion": 8.0,
    },
    "balanced": {
        "K": 20,
        "rating_min": 13.0,
        "max_unrated_share": 0.20,
        "max_share_per_sector": 0.35,
        "rho_pair_max": 0.80,
        "alpha": 1.0,
        "beta": 0.5,
        "gamma": 0.5,
        "delta": 1.0,
        "mv_risk_aversion": 3.0,
    },
    "aggressive": {
        "K": 10,
        "rating_min": 0.0,
        "max_unrated_share": 0.50,
        "max_share_per_sector": 0.50,
        "rho_pair_max": 0.85,
        "alpha": 0.3,
        "beta": 0.1,
        "gamma": 0.2,
        "delta": 2.0,
        "mv_risk_aversion": 1.0,
    },
}


class PortfolioModel:
    """End-to-end Graph + ML + Constrained Portfolio Optimization orchestrator."""

    def __init__(self, dao: Optional[DAO] = None) -> None:
        self._dao = dao if dao is not None else DAO()
        self.prices_df: Optional[pd.DataFrame] = None
        self.volumes_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.stocks: Dict[str, Stock] = {}
        self.returns_df: Optional[pd.DataFrame] = None

        self.current_rho: Optional[pd.DataFrame] = None
        self.current_Sigma_sh: Optional[pd.DataFrame] = None
        self.current_mu: Optional[pd.Series] = None
        self.map_has_rating: Dict[str, bool] = {}

        self.current_graph: Optional[nx.Graph] = None
        self.reduced_universe: List[str] = []
        self.selector_universe: List[str] = []

    def load_data(self, as_of_date: Optional[pd.Timestamp] = None) -> None:
        """Load market prices, volumes, credit ratings, and Stock objects."""
        prices, ratings, stock_dict = self._dao.load_universe(as_of_date=as_of_date)
        volumes = self._dao.get_volumes_df()
        if as_of_date is not None:
            cutoff = pd.Timestamp(as_of_date)
            prices = prices.loc[:cutoff]
            volumes = volumes.loc[:cutoff]

        self.prices_df = prices
        self.volumes_df = volumes
        self.ratings_df = ratings
        self.stocks = stock_dict
        self.returns_df = RiskEstimator.compute_returns(prices)
        self.map_has_rating = {t: (s.rating_score is not None) for t, s in self.stocks.items()}

    def estimate_risk(
        self,
        lookback_days: Optional[int] = None,
        shrink_method: Literal["ledoit_wolf", "diagonal", "identity"] = "ledoit_wolf",
        shrink_lambda: float = 0.1,
        mu_override: Optional[pd.Series] = None,
    ) -> None:
        """Estimate correlation, shrinkage covariance, and expected return vector."""
        if self.returns_df is None:
            raise RuntimeError("Call load_data() before estimate_risk().")

        R = self.returns_df.iloc[-lookback_days:] if lookback_days is not None else self.returns_df
        rho, Sigma_sh, mu = RiskEstimator.estimate_from_returns(
            R,
            shrink_lambda=shrink_lambda,
            shrink_method=shrink_method,
        )
        if mu_override is not None:
            common_mu = mu_override.reindex(mu.index).fillna(mu)
            mu = common_mu

        self.current_rho = rho
        self.current_Sigma_sh = Sigma_sh
        self.current_mu = mu
        self.current_graph = None
        self.reduced_universe = []
        self.selector_universe = []

    def build_reduced_universe(
        self,
        tau: Optional[float] = 0.30,
        k: Optional[int] = 10,
        max_size: int = 120,
        max_unrated_share: float = 1.0,
        min_rating_score: float = 13.0,
        target_rated_share: float = 0.70,
    ) -> List[str]:
        """Filter correlation graph via threshold/k-NN and select low-centrality nodes."""
        if self.current_rho is None:
            raise RuntimeError("Call estimate_risk() before build_reduced_universe().")

        rho_full = self.current_rho
        tickers_all = list(rho_full.columns)
        if max_unrated_share == 0.0:
            base_tickers = [t for t in tickers_all if self.map_has_rating.get(t, False)]
        else:
            base_tickers = tickers_all

        rho = rho_full.loc[base_tickers, base_tickers]
        G, adj, _ = GraphBuilder.build_filtered_graph(rho=rho, tau=tau, k=k, signed=False)
        self.current_graph = G

        strength = adj.sum(axis=1)
        all_candidates = list(strength.index)
        pool_rated, pool_unrated = [], []
        for t in all_candidates:
            st = self.stocks.get(t)
            rs = st.rating_score if st is not None else None
            if rs is not None and rs >= min_rating_score:
                pool_rated.append(t)
            else:
                pool_unrated.append(t)

        max_size = min(max_size, len(all_candidates))
        if max_unrated_share == 0.0:
            n_rated_target, n_unrated_target = max_size, 0
        else:
            eff_unrated = min(1.0 - target_rated_share, max_unrated_share)
            n_rated_target = int(round(max_size * (1.0 - eff_unrated)))
            n_unrated_target = max_size - n_rated_target

        n_rated = min(n_rated_target, len(pool_rated))
        n_unrated = min(n_unrated_target, len(pool_unrated))

        sel_rated = list(strength.loc[pool_rated].sort_values(ascending=True).index[:n_rated]) if pool_rated else []
        sel_unrated = list(strength.loc[pool_unrated].sort_values(ascending=True).index[:n_unrated]) if pool_unrated else []
        selected = set(sel_rated + sel_unrated)

        if len(selected) < max_size:
            rem = [t for t in all_candidates if t not in selected]
            extra = list(strength.loc[rem].sort_values(ascending=True).index[: max_size - len(selected)])
            selected.update(extra)

        self.reduced_universe = sorted(selected)
        return self.reduced_universe

    def optimize_portfolio(
        self,
        profile: Literal["conservative", "balanced", "aggressive"] = "balanced",
        weights_mode: Literal["eq", "min_vol", "mv", "hrp"] = "hrp",
        k_override: Optional[int] = None,
        use_reduced_universe: bool = True,
    ) -> Tuple[Optional[List[str]], Dict[str, float], Optional[float]]:
        """Run graph-diversified asset selection and weight optimization."""
        if self.current_rho is None or self.current_mu is None or self.current_Sigma_sh is None:
            raise RuntimeError("Call estimate_risk() before optimize_portfolio().")

        params = dict(PROFILE_CONFIGS[profile])
        if k_override is not None:
            params["K"] = int(k_override)

        base_universe = (
            [t for t in self.reduced_universe if t in self.current_rho.columns]
            if (use_reduced_universe and self.reduced_universe)
            else list(self.current_rho.columns)
        )

        universe = PortfolioSelector.build_selector_universe(
            base_universe=base_universe,
            K=int(params["K"]),
            mu=self.current_mu,
            Sigma_sh=self.current_Sigma_sh,
            stocks=self.stocks,
        )
        self.selector_universe = list(universe)

        rating_scores = {t: (self.stocks[t].rating_score if t in self.stocks else None) for t in universe}
        sectors = {t: (self.stocks[t].sector if t in self.stocks else None) for t in universe}
        has_rating = {t: (rating_scores[t] is not None) for t in universe}
        mu_dict = {t: float(self.current_mu.loc[t]) for t in universe if t in self.current_mu.index}

        candidati = PortfolioSelector.sort_candidates(universe, rating_scores, has_rating, mu_dict)
        selector = PortfolioSelector(
            rho=self.current_rho.loc[universe, universe],
            rating_scores=rating_scores,
            sectors=sectors,
            has_rating=has_rating,
            mu=mu_dict,
            params=params,
        )
        best_subset, best_score = selector.select(candidati=candidati, method="fast")
        if not best_subset:
            return None, {}, None

        weights = PortfolioWeights.compute(
            tickers=best_subset,
            mode=weights_mode,
            mu=self.current_mu,
            Sigma_sh=self.current_Sigma_sh,
            risk_aversion=float(params["mv_risk_aversion"]),
        )
        return best_subset, weights, best_score
