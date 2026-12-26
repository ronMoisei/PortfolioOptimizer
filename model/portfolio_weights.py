from __future__ import annotations

from typing import Dict, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


class PortfolioWeights:
    """Portfolio weight allocators: Equal Weight, Min-Vol, Constrained MV (SLSQP), and HRP."""

    @staticmethod
    def _equal_weights(tickers: Sequence[str]) -> Dict[str, float]:
        tickers = list(tickers)
        n = len(tickers)
        if n == 0:
            return {}
        w = 1.0 / n
        return {t: float(w) for t in tickers}

    @staticmethod
    def _clamp_and_normalize(
        w: np.ndarray,
        w_min: float,
        w_max: float,
    ) -> np.ndarray:
        """Project weights onto simplex with box bounds [w_min, w_max]."""
        n = len(w)
        if n == 0:
            return w
        w = np.maximum(w, 0.0)
        if w.sum() <= 0:
            return np.ones(n) / n
        w = w / w.sum()
        if w_min * n > 1.0 + 1e-9 or w_max * n < 1.0 - 1e-9:
            return np.ones(n) / n

        for _ in range(25):
            w = np.clip(w, w_min, w_max)
            diff = 1.0 - w.sum()
            if abs(diff) < 1e-9:
                break
            if diff > 0:
                free = w < (w_max - 1e-9)
            else:
                free = w > (w_min + 1e-9)
            if not np.any(free):
                break
            w[free] += diff * (w[free] / np.maximum(w[free].sum(), 1e-12)) if w[free].sum() > 0 else diff / free.sum()
        return w / w.sum()

    @staticmethod
    def _solve_slsqp_qp(
        tickers: Sequence[str],
        mu: Optional[pd.Series],
        Sigma_sh: Optional[pd.DataFrame],
        risk_aversion: float = 3.0,
        min_vol_only: bool = False,
        w_min: Optional[float] = None,
        w_max: Optional[float] = None,
        ridge: float = 1e-5,
    ) -> Dict[str, float]:
        tickers = list(tickers)
        n = len(tickers)
        if n == 0:
            return {}
        if Sigma_sh is None or any(t not in Sigma_sh.index or t not in Sigma_sh.columns for t in tickers):
            return PortfolioWeights._equal_weights(tickers)
        if not min_vol_only and (mu is None or any(t not in mu.index for t in tickers)):
            return PortfolioWeights._equal_weights(tickers)

        # Annualize daily covariance and expected returns for well-scaled QP
        Sigma_ann = Sigma_sh.loc[tickers, tickers].astype(float).values * 252.0
        Sigma_ann = 0.5 * (Sigma_ann + Sigma_ann.T) + ridge * np.eye(n)
        mu_ann = (
            np.zeros(n)
            if min_vol_only
            else mu.loc[tickers].astype(float).values * 252.0
        )

        lo = (1.0 / (2.0 * n)) if w_min is None else float(w_min)
        hi = min(0.25, 3.0 / n) if w_max is None else float(w_max)
        if lo * n > 1.0 - 1e-6:
            lo = 0.0
        if hi * n < 1.0 + 1e-6:
            hi = 1.0

        bounds = [(lo, hi) for _ in range(n)]
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        w0 = np.ones(n) / n

        if min_vol_only:
            def obj(w: np.ndarray) -> float:
                return float(w @ Sigma_ann @ w)
        else:
            lam = max(float(risk_aversion), 1e-4)

            def obj(w: np.ndarray) -> float:
                return float(0.5 * lam * (w @ Sigma_ann @ w) - (mu_ann @ w))

        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 300},
        )
        if not res.success or not np.all(np.isfinite(res.x)):
            return PortfolioWeights._equal_weights(tickers)

        w_opt = PortfolioWeights._clamp_and_normalize(res.x, lo, hi)
        return {t: float(wi) for t, wi in zip(tickers, w_opt)}

    @staticmethod
    def _hrp_weights(
        tickers: Sequence[str],
        Sigma_sh: Optional[pd.DataFrame],
        w_min: Optional[float] = None,
        w_max: Optional[float] = None,
    ) -> Dict[str, float]:
        """Hierarchical Risk Parity (Lopez de Prado, 2016) allocation."""
        tickers = list(tickers)
        n = len(tickers)
        if n == 0:
            return {}
        if n == 1:
            return {tickers[0]: 1.0}
        if Sigma_sh is None or any(t not in Sigma_sh.index or t not in Sigma_sh.columns for t in tickers):
            return PortfolioWeights._equal_weights(tickers)

        cov = Sigma_sh.loc[tickers, tickers].astype(float).values * 252.0
        cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(n)
        std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)

        dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)
        link = linkage(condensed, method="single")
        sort_ix = leaves_list(link).tolist()

        weights = pd.Series(1.0, index=sort_ix)
        clusters = [sort_ix]

        def cluster_var(items: list[int]) -> float:
            sub_cov = cov[np.ix_(items, items)]
            inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-12)
            ivp = inv_diag / inv_diag.sum()
            return float(ivp @ sub_cov @ ivp)

        while clusters:
            next_clusters = []
            for cluster in clusters:
                if len(cluster) <= 1:
                    continue
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]
                v_left = cluster_var(left)
                v_right = cluster_var(right)
                alpha = 1.0 - v_left / max(v_left + v_right, 1e-12)
                weights.loc[left] *= alpha
                weights.loc[right] *= (1.0 - alpha)
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)
            clusters = next_clusters

        w_arr = weights.reindex(range(n)).values.astype(float)
        if w_min is not None or w_max is not None:
            lo = 0.0 if w_min is None else float(w_min)
            hi = 1.0 if w_max is None else float(w_max)
            w_arr = PortfolioWeights._clamp_and_normalize(w_arr, lo, hi)
        else:
            w_arr = w_arr / w_arr.sum()

        return {t: float(wi) for t, wi in zip(tickers, w_arr)}

    @staticmethod
    def compute(
        tickers: Sequence[str],
        mode: Literal["eq", "min_vol", "mv", "hrp"] = "mv",
        mu: Optional[pd.Series] = None,
        Sigma_sh: Optional[pd.DataFrame] = None,
        risk_aversion: float = 3.0,
        w_min: Optional[float] = None,
        w_max: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute portfolio weights under the selected allocation strategy."""
        tickers = list(tickers)
        if mode == "eq" or Sigma_sh is None:
            return PortfolioWeights._equal_weights(tickers)
        if mode == "hrp":
            return PortfolioWeights._hrp_weights(tickers, Sigma_sh=Sigma_sh, w_min=w_min, w_max=w_max)
        if mode == "min_vol":
            return PortfolioWeights._solve_slsqp_qp(
                tickers=tickers,
                mu=mu,
                Sigma_sh=Sigma_sh,
                min_vol_only=True,
                w_min=w_min,
                w_max=w_max,
            )
        return PortfolioWeights._solve_slsqp_qp(
            tickers=tickers,
            mu=mu,
            Sigma_sh=Sigma_sh,
            risk_aversion=risk_aversion,
            min_vol_only=False,
            w_min=w_min,
            w_max=w_max,
        )
