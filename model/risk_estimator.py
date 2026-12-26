from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


class RiskEstimator:
    """Return preprocessing, winsorization, and Ledoit-Wolf / shrinkage covariance estimation."""

    @staticmethod
    def compute_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
        """Compute daily log-returns r_{i,t} = log(p_{i,t} / p_{i,t-1})."""
        prices = prices_df.sort_index().astype(float)
        return np.log(prices / prices.shift(1))

    @staticmethod
    def winsorize(
        returns_df: pd.DataFrame,
        lower: float = 0.01,
        upper: float = 0.99,
    ) -> pd.DataFrame:
        """Clip column-wise returns to [lower, upper] quantiles."""
        if not (0.0 <= lower < upper <= 1.0):
            raise ValueError("lower and upper must be quantiles in [0, 1] with lower < upper.")
        qs = returns_df.quantile([lower, upper], axis=0)
        return returns_df.clip(lower=qs.loc[lower], upper=qs.loc[upper], axis=1)

    @staticmethod
    def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        denom = np.outer(std, std)
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return corr

    @staticmethod
    def estimate_corr_cov_mu(
        returns_window: pd.DataFrame,
        shrink_lambda: float = 0.1,
        min_non_na_ratio: float = 0.8,
        shrink_method: Literal["ledoit_wolf", "diagonal", "identity"] = "ledoit_wolf",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Estimate correlation matrix rho, shrinkage covariance Sigma_sh, and mean mu."""
        if returns_window is None or returns_window.empty:
            raise ValueError("returns_window is empty.")

        R = returns_window.dropna(how="all").copy()
        if R.empty:
            raise ValueError("returns_window is empty after dropping all-NaN rows.")

        valid_counts = R.notna().sum(axis=0)
        min_non_na = int(np.ceil(min_non_na_ratio * len(R)))
        valid_cols = valid_counts[valid_counts >= min_non_na].index.tolist()
        R = R[valid_cols]

        if R.shape[1] < 2:
            raise ValueError("Fewer than 2 valid assets to estimate rho and Sigma.")

        R = R.fillna(R.mean(axis=0))
        mu = R.mean(axis=0)

        if shrink_method == "ledoit_wolf":
            lw = LedoitWolf(assume_centered=False).fit(R.values)
            Sigma_arr = lw.covariance_
            rho_arr = RiskEstimator._cov_to_corr(Sigma_arr)
            Sigma_sh = pd.DataFrame(Sigma_arr, index=R.columns, columns=R.columns)
            rho = pd.DataFrame(rho_arr, index=R.columns, columns=R.columns)
            return rho, Sigma_sh, mu

        if not (0.0 <= shrink_lambda <= 1.0):
            raise ValueError("shrink_lambda must be in [0, 1].")

        Sigma = R.cov()
        rho = R.corr()

        if shrink_method == "diagonal":
            Tmat = pd.DataFrame(
                np.diag(np.diag(Sigma.values)),
                index=Sigma.index,
                columns=Sigma.columns,
            )
        elif shrink_method == "identity":
            avg_var = float(np.mean(np.diag(Sigma.values)))
            Tmat = pd.DataFrame(
                np.eye(Sigma.shape[0]) * avg_var,
                index=Sigma.index,
                columns=Sigma.columns,
            )
        else:
            raise ValueError(f"Unsupported shrink_method: {shrink_method}")

        Sigma_sh = (1.0 - shrink_lambda) * Sigma + shrink_lambda * Tmat
        return rho, Sigma_sh, mu

    @staticmethod
    def estimate_from_returns(
        returns_df: pd.DataFrame,
        shrink_lambda: float = 0.1,
        min_non_na_ratio: float = 0.8,
        winsor_lower: Optional[float] = 0.01,
        winsor_upper: Optional[float] = 0.99,
        shrink_method: Literal["ledoit_wolf", "diagonal", "identity"] = "ledoit_wolf",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Winsorize returns (optional) and estimate rho, Sigma_sh, and mu."""
        if returns_df is None or returns_df.empty:
            raise ValueError("returns_df is empty.")

        R = returns_df.copy()
        if winsor_lower is not None and winsor_upper is not None:
            R = RiskEstimator.winsorize(R, lower=winsor_lower, upper=winsor_upper)

        return RiskEstimator.estimate_corr_cov_mu(
            R,
            shrink_lambda=shrink_lambda,
            min_non_na_ratio=min_non_na_ratio,
            shrink_method=shrink_method,
        )
