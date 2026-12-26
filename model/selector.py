from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from model.stock import Stock


class PortfolioSelector:
    """Combinatorial & local-search portfolio selector with normalized multi-objective scoring."""

    def __init__(
        self,
        rho: pd.DataFrame,
        rating_scores: Mapping[str, Optional[float]],
        sectors: Mapping[str, Optional[str]],
        has_rating: Mapping[str, bool],
        mu: Mapping[str, float],
        params: Mapping[str, Any],
    ) -> None:
        self.rho = rho
        self.rating_scores = rating_scores
        self.sectors = sectors
        self.has_rating = has_rating
        self.mu = mu
        self.params = params

        self.K = int(params.get("K", 20))
        self.rating_min = float(params.get("rating_min", 0.0))
        self.max_unrated_share = float(params.get("max_unrated_share", 1.0))
        self.max_share_per_sector = float(params.get("max_share_per_sector", 1.0))
        self.max_count_per_sector_param = params.get("max_count_per_sector", None)
        self.rho_pair_max = params.get("rho_pair_max", None)

        self.alpha = float(params.get("alpha", 1.0))
        self.beta = float(params.get("beta", 0.5))
        self.gamma = float(params.get("gamma", 0.5))
        self.delta = float(params.get("delta", 1.0))

        self.max_count_per_sector: Optional[int] = None
        if self.max_count_per_sector_param is not None:
            self.max_count_per_sector = int(self.max_count_per_sector_param)
        elif self.max_share_per_sector < 1.0 and self.K > 0:
            self.max_count_per_sector = max(
                1, int(np.floor(self.max_share_per_sector * self.K + 1e-9))
            )

        self.max_unrated_count: int = (
            int(np.floor(self.max_unrated_share * self.K + 1e-9))
            if self.max_unrated_share < 1.0
            else self.K
        )

        # Precompute cross-sectionally normalized mu and rating in [0, 1]
        self.mu_norm: Dict[str, float] = self._normalize_mu(mu)
        self.rating_norm: Dict[str, float] = self._normalize_ratings(rating_scores, has_rating)

        self.best_subset: Optional[List[str]] = None
        self.best_score: float = float("-inf")

    @staticmethod
    def _normalize_mu(mu: Mapping[str, float]) -> Dict[str, float]:
        vals = [float(v) for v in mu.values() if v is not None and np.isfinite(v)]
        if len(vals) < 2:
            return {k: 0.5 for k in mu}
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        if std_v < 1e-12:
            return {k: 0.5 for k in mu}
        out: Dict[str, float] = {}
        for k, v in mu.items():
            if v is None or not np.isfinite(v):
                out[k] = 0.0
            else:
                z = float(np.clip((float(v) - mean_v) / std_v, -3.0, 3.0))
                out[k] = (z + 3.0) / 6.0
        return out

    @staticmethod
    def _normalize_ratings(
        rating_scores: Mapping[str, Optional[float]],
        has_rating: Mapping[str, bool],
    ) -> Dict[str, float]:
        # Scale standard 1..22 credit score onto [0, 1]
        out: Dict[str, float] = {}
        for k, v in rating_scores.items():
            if has_rating.get(k, False) and v is not None and np.isfinite(v):
                out[k] = float(np.clip((float(v) - 1.0) / 21.0, 0.0, 1.0))
            else:
                out[k] = 0.0
        return out

    @staticmethod
    def build_default_params() -> Dict[str, Any]:
        return {
            "K": 20,
            "rating_min": 13.0,
            "max_share_per_sector": 0.35,
            "rho_pair_max": 0.80,
            "max_unrated_share": 0.20,
            "alpha": 1.0,
            "beta": 0.5,
            "gamma": 0.5,
            "delta": 1.0,
        }

    @staticmethod
    def build_selector_universe(
        base_universe: List[str],
        K: int,
        mu: pd.Series | Mapping[str, float] | None,
        Sigma_sh: pd.DataFrame | None,
        stocks: Mapping[str, Stock],
        a1: float = 1.0,
        a2: float = 0.5,
        a3: float = 0.3,
        min_size: int = 60,
        factor: int = 5,
    ) -> List[str]:
        """Pre-filter candidates using standardized expected return, volatility, and credit score."""
        if not base_universe:
            return []
        if mu is None or Sigma_sh is None:
            return list(base_universe)

        mu_series = mu if isinstance(mu, pd.Series) else pd.Series(mu, dtype=float)
        mu_vals: List[float] = []
        sig_vals: List[float] = []
        raw_rows: List[Tuple[str, float, float, Optional[float]]] = []

        for t in base_universe:
            mu_i = float(mu_series.loc[t]) if t in mu_series.index and pd.notna(mu_series.loc[t]) else 0.0
            if t in Sigma_sh.index and t in Sigma_sh.columns and pd.notna(Sigma_sh.loc[t, t]):
                var_i = float(Sigma_sh.loc[t, t])
                sig_i = float(np.sqrt(max(var_i, 0.0)))
            else:
                sig_i = 0.0
            stock = stocks.get(t)
            r = stock.rating_score if stock is not None else None
            mu_vals.append(mu_i)
            sig_vals.append(sig_i)
            raw_rows.append((t, mu_i, sig_i, r))

        mu_mean, mu_std = float(np.mean(mu_vals)), max(float(np.std(mu_vals)), 1e-12)
        sig_mean, sig_std = float(np.mean(sig_vals)), max(float(np.std(sig_vals)), 1e-12)

        scores: Dict[str, float] = {}
        for t, mu_i, sig_i, r in raw_rows:
            mu_z = float(np.clip((mu_i - mu_mean) / mu_std, -3.0, 3.0))
            sig_z = float(np.clip((sig_i - sig_mean) / sig_std, -3.0, 3.0))
            r_norm = float(np.clip((r - 1.0) / 21.0, 0.0, 1.0)) if r is not None else 0.0
            scores[t] = a1 * mu_z - a2 * sig_z + a3 * r_norm

        sorted_tickers = sorted(base_universe, key=lambda x: scores.get(x, float("-inf")), reverse=True)
        max_dim = len(sorted_tickers) if K <= 0 else max(factor * K, min_size)
        return sorted_tickers[: min(max_dim, len(sorted_tickers))]

    @staticmethod
    def sort_candidates(
        tickers: Sequence[str],
        rating_scores: Mapping[str, Optional[float]],
        has_rating: Mapping[str, bool],
        mu: Mapping[str, float],
    ) -> List[str]:
        def sort_key(t: str):
            hr = has_rating.get(t, False)
            rs = rating_scores.get(t)
            rs_val = rs if rs is not None else -1e9
            mu_val = mu.get(t, 0.0)
            return (0 if hr else 1, -rs_val, -mu_val)

        return sorted(tickers, key=sort_key)

    def _avg_corr(self, subset: Sequence[str], use_abs: bool = True) -> float:
        n = len(subset)
        if n < 2:
            return 0.0
        mat = self.rho.loc[subset, subset].values
        iu = np.triu_indices(n, k=1)
        vals = mat[iu]
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return 0.0
        if use_abs:
            vals = np.abs(vals)
        return float(vals.mean())

    def _sector_penalty(self, subset: Sequence[str]) -> float:
        n = len(subset)
        if n == 0:
            return 0.0
        max_share = max(0.0, self.max_share_per_sector)
        counts: Dict[str, int] = {}
        for t in subset:
            sec = self.sectors.get(t)
            if sec is not None:
                counts[sec] = counts.get(sec, 0) + 1
        return float(sum(max(0.0, c / n - max_share) for c in counts.values()))

    def score_subset(self, subset: Sequence[str]) -> float:
        """Compute normalized multi-objective portfolio selection score."""
        if not subset:
            return float("-inf")
        mean_corr = self._avg_corr(subset, use_abs=True)
        mean_rating = float(np.mean([self.rating_norm.get(t, 0.0) for t in subset]))
        pen_sector = self._sector_penalty(subset)
        mean_mu_norm = float(np.mean([self.mu_norm.get(t, 0.5) for t in subset]))
        return float(
            self.alpha * (-mean_corr)
            + self.beta * mean_rating
            - self.gamma * pen_sector
            + self.delta * mean_mu_norm
        )

    def _is_eligible(self, ticker: str) -> bool:
        if self.has_rating.get(ticker, False):
            rs = self.rating_scores.get(ticker)
            if rs is not None and rs < self.rating_min:
                return False
        elif self.max_unrated_count == 0:
            return False
        return True

    def _can_add(self, partial: Sequence[str], new_t: str) -> bool:
        if not self._is_eligible(new_t):
            return False

        if self.max_unrated_share < 1.0:
            n_unrated = sum(1 for t in partial if not self.has_rating.get(t, False))
            if not self.has_rating.get(new_t, False):
                n_unrated += 1
            if n_unrated > self.max_unrated_count:
                return False

        if self.max_count_per_sector is not None:
            sec_new = self.sectors.get(new_t)
            if sec_new is not None:
                count_sec = sum(1 for t in partial if self.sectors.get(t) == sec_new)
                if count_sec + 1 > self.max_count_per_sector:
                    return False

        if self.rho_pair_max is not None:
            rho_max = float(self.rho_pair_max)
            for t in partial:
                if t in self.rho.index and new_t in self.rho.columns:
                    cij = self.rho.loc[t, new_t]
                    if pd.notna(cij) and abs(float(cij)) > rho_max:
                        return False

        return True

    def _select_fast(self, candidati: Sequence[str], max_swaps: int = 3) -> Tuple[Optional[List[str]], float]:
        """Greedy construction followed by 1-swap local search."""
        eligible = [t for t in candidati if self._is_eligible(t)]
        if len(eligible) < self.K:
            return None, float("-inf")

        # 1) Greedy construction
        selected: List[str] = []
        pool = list(eligible)
        for _ in range(self.K):
            best_t = None
            best_s = float("-inf")
            for t in pool:
                if t in selected or not self._can_add(selected, t):
                    continue
                s = self.score_subset(selected + [t])
                if s > best_s:
                    best_s = s
                    best_t = t
            if best_t is None:
                return None, float("-inf")
            selected.append(best_t)

        best_score = self.score_subset(selected)

        # 2) 1-swap local search
        selected_set = set(selected)
        for _ in range(max_swaps):
            improved = False
            for idx in range(len(selected)):
                removed = selected[idx]
                base = [selected[j] for j in range(len(selected)) if j != idx]
                best_cand = None
                best_cand_score = best_score + 1e-9
                for cand in eligible:
                    if cand in selected_set:
                        continue
                    if not self._can_add(base, cand):
                        continue
                    s = self.score_subset(base + [cand])
                    if s > best_cand_score:
                        best_cand_score = s
                        best_cand = cand
                if best_cand is not None:
                    selected_set.remove(removed)
                    selected_set.add(best_cand)
                    selected[idx] = best_cand
                    best_score = best_cand_score
                    improved = True
            if not improved:
                break

        return selected, float(best_score)

    def _ricorsione(self, partial: List[str], start_idx: int, candidati: Sequence[str]) -> None:
        if len(partial) == self.K:
            s = self.score_subset(partial)
            if s > self.best_score:
                self.best_score = s
                self.best_subset = list(partial)
            return

        if len(partial) + (len(candidati) - start_idx) < self.K:
            return

        for i in range(start_idx, len(candidati)):
            t = candidati[i]
            if not self._can_add(partial, t):
                continue
            partial.append(t)
            self._ricorsione(partial, i + 1, candidati)
            partial.pop()

    def select(
        self,
        candidati: Sequence[str],
        method: Literal["fast", "exact"] = "fast",
    ) -> Tuple[Optional[List[str]], float]:
        """Select K assets satisfying all hard constraints."""
        self.best_subset = None
        self.best_score = float("-inf")

        if method == "exact" and self.K <= 6:
            eligible = [t for t in candidati if self._is_eligible(t)]
            self._ricorsione([], 0, eligible)
            return self.best_subset, self.best_score

        subset, score = self._select_fast(candidati)
        self.best_subset = subset
        self.best_score = score
        return subset, score
