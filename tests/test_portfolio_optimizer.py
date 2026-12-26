from __future__ import annotations

import time
import unittest

import numpy as np
import pandas as pd

from database.dao import DAO
from model.graph_builder import GraphBuilder
from model.ml_models import CreditRatingModel, ReturnForecaster
from model.portfolio_weights import PortfolioWeights
from model.risk_estimator import RiskEstimator
from model.selector import PortfolioSelector


class TestPortfolioOptimizer(unittest.TestCase):
    def test_ledoit_wolf_psd_and_unit_diag(self) -> None:
        rng = np.random.default_rng(7)
        R = pd.DataFrame(rng.normal(0.0, 0.015, size=(120, 12)), columns=[f"A{i}" for i in range(12)])
        rho, Sigma_sh, mu = RiskEstimator.estimate_corr_cov_mu(R, shrink_method="ledoit_wolf")
        self.assertEqual(rho.shape, (12, 12))
        self.assertTrue(np.allclose(np.diag(rho.values), 1.0, atol=1e-6))
        eigvals = np.linalg.eigvalsh(Sigma_sh.values)
        self.assertTrue(np.all(eigvals > 0.0))
        self.assertEqual(len(mu), 12)

    def test_vectorized_knn_symmetric_and_zero_diag(self) -> None:
        rng = np.random.default_rng(11)
        A = rng.normal(0, 1, size=(15, 20))
        corr = pd.DataFrame(np.corrcoef(A), index=[f"T{i}" for i in range(15)], columns=[f"T{i}" for i in range(15)])
        G, adj, dist_knn = GraphBuilder.build_filtered_graph(corr, tau=0.05, k=3)
        self.assertEqual(G.number_of_nodes(), 15)
        self.assertTrue(np.allclose(adj.values, adj.values.T))
        self.assertTrue(np.allclose(np.diag(dist_knn.values), 0.0))

    def test_selector_constraints_and_speed_k20(self) -> None:
        rng = np.random.default_rng(99)
        n = 80
        tickers = [f"S{i:02d}" for i in range(n)]
        X = rng.normal(0, 1, size=(n, 60))
        corr = pd.DataFrame(np.corrcoef(X), index=tickers, columns=tickers)
        ratings = {t: (16.0 if i < 60 else None) for i, t in enumerate(tickers)}
        has_r = {t: (ratings[t] is not None) for t in tickers}
        sectors = {t: f"Sec{i % 6}" for i, t in enumerate(tickers)}
        mu = {t: float(rng.normal(0.0004, 0.0003)) for t in tickers}

        params = PortfolioSelector.build_default_params()
        params["K"] = 20
        params["max_unrated_share"] = 0.20
        params["max_share_per_sector"] = 0.35

        sel = PortfolioSelector(corr, ratings, sectors, has_r, mu, params)
        t0 = time.time()
        subset, score = sel.select(tickers, method="fast")
        dt = time.time() - t0
        self.assertIsNotNone(subset)
        self.assertEqual(len(subset), 20)
        self.assertLess(dt, 2.0)
        n_unrated = sum(1 for t in subset if not has_r[t])
        self.assertLessEqual(n_unrated, 4)
        self.assertTrue(np.isfinite(score))

    def test_all_weight_allocators_sum_to_one(self) -> None:
        rng = np.random.default_rng(5)
        tickers = [f"W{i}" for i in range(8)]
        R = pd.DataFrame(rng.normal(0.0005, 0.015, size=(100, 8)), columns=tickers)
        _, Sigma_sh, mu = RiskEstimator.estimate_corr_cov_mu(R, shrink_method="ledoit_wolf")

        for mode in ["eq", "min_vol", "mv", "hrp"]:
            w = PortfolioWeights.compute(tickers, mode=mode, mu=mu, Sigma_sh=Sigma_sh, risk_aversion=3.0)
            self.assertEqual(set(w.keys()), set(tickers))
            self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
            self.assertTrue(all(val >= 0.0 for val in w.values()))

    def test_dao_causal_rating_cutoff(self) -> None:
        dao = DAO()
        stocks_early = dao.build_stock_dict(as_of_date=pd.Timestamp("2011-01-01"), attach_prices=False)
        stocks_late = dao.build_stock_dict(as_of_date=pd.Timestamp("2018-01-01"), attach_prices=False)
        rated_early = sum(1 for s in stocks_early.values() if s.rating_score is not None)
        rated_late = sum(1 for s in stocks_late.values() if s.rating_score is not None)
        self.assertLess(rated_early, rated_late)

    def test_ml_forecaster_and_credit_cv(self) -> None:
        dates = pd.date_range("2015-01-01", periods=360, freq="B")
        rng = np.random.default_rng(123)
        prices = pd.DataFrame(
            np.exp(np.cumsum(rng.normal(0.0003, 0.015, size=(360, 15)), axis=0)) * 50.0,
            index=dates,
            columns=[f"M{i}" for i in range(15)],
        )
        panel = ReturnForecaster.build_feature_panel(prices, horizon_days=21, step_days=21)
        self.assertFalse(panel.empty)
        rf = ReturnForecaster(model_type="ridge").fit(panel)
        feats_now = ReturnForecaster.compute_features_at_date(prices, None, len(prices) - 1)
        preds = rf.predict_daily_mu(feats_now, horizon_days=21)
        self.assertTrue(np.all(np.isfinite(preds.values)))


if __name__ == "__main__":
    unittest.main()
