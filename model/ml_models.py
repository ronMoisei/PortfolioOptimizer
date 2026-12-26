from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from database.dao import FINANCIAL_RATIO_COLS

RETURN_FEATURE_COLS: List[str] = [
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252d",
    "mom_12_1",
    "rev_5d",
    "vol_21d",
    "vol_63d",
    "sharpe_63d",
    "max_dd_63d",
    "rsi_14",
    "vol_ratio_21_63",
]


class ReturnForecaster:
    """Walk-forward cross-sectional expected-return forecaster (Ridge or HistGBM)."""

    def __init__(
        self,
        model_type: Literal["ridge", "gbm"] = "ridge",
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.random_state = random_state
        self.pipeline = self._build_pipeline(model_type, random_state)
        self.is_fitted = False

    @staticmethod
    def _build_pipeline(model_type: str, random_state: int) -> Pipeline:
        if model_type == "ridge":
            return Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=100.0)),
                ]
            )
        if model_type == "gbm":
            return Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            max_depth=3,
                            learning_rate=0.05,
                            max_iter=100,
                            min_samples_leaf=30,
                            l2_regularization=10.0,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
        raise ValueError(f"Unsupported model_type: {model_type}")

    @staticmethod
    def compute_features_at_date(
        prices_df: pd.DataFrame,
        volumes_df: Optional[pd.DataFrame],
        as_of_idx: int,
    ) -> pd.DataFrame:
        """Compute strictly causal cross-sectional features using data up to as_of_idx."""
        if as_of_idx < 252:
            raise ValueError("Need at least 252 trailing trading days to compute features.")

        p_hist = prices_df.iloc[: as_of_idx + 1]
        r_hist = np.log(p_hist / p_hist.shift(1))

        ret_5d = np.log(p_hist.iloc[-1] / p_hist.iloc[-6])
        ret_21d = np.log(p_hist.iloc[-1] / p_hist.iloc[-22])
        ret_63d = np.log(p_hist.iloc[-1] / p_hist.iloc[-64])
        ret_126d = np.log(p_hist.iloc[-1] / p_hist.iloc[-127])
        ret_252d = np.log(p_hist.iloc[-1] / p_hist.iloc[-253])
        mom_12_1 = ret_252d - ret_21d

        vol_21d = r_hist.iloc[-21:].std(axis=0) * np.sqrt(252.0)
        vol_63d = r_hist.iloc[-63:].std(axis=0) * np.sqrt(252.0)
        sharpe_63d = (ret_63d * 4.0) / vol_63d.replace(0.0, np.nan)

        win_63 = p_hist.iloc[-63:]
        roll_max = win_63.cummax(axis=0)
        max_dd_63d = (win_63 / roll_max - 1.0).min(axis=0)

        diff_14 = p_hist.diff().iloc[-14:]
        gains = diff_14.clip(lower=0.0).mean(axis=0)
        losses = (-diff_14.clip(upper=0.0)).mean(axis=0)
        rs = gains / losses.replace(0.0, np.nan)
        rsi_14 = 100.0 - (100.0 / (1.0 + rs))
        rsi_14 = rsi_14.fillna(50.0)

        if volumes_df is not None:
            v_hist = volumes_df.iloc[: as_of_idx + 1]
            v21 = v_hist.iloc[-21:].mean(axis=0)
            v63 = v_hist.iloc[-63:].mean(axis=0).replace(0.0, np.nan)
            vol_ratio_21_63 = (v21 / v63).fillna(1.0)
        else:
            vol_ratio_21_63 = pd.Series(1.0, index=p_hist.columns)

        feats = pd.DataFrame(
            {
                "ret_21d": ret_21d,
                "ret_63d": ret_63d,
                "ret_126d": ret_126d,
                "ret_252d": ret_252d,
                "mom_12_1": mom_12_1,
                "rev_5d": ret_5d,
                "vol_21d": vol_21d,
                "vol_63d": vol_63d,
                "sharpe_63d": sharpe_63d,
                "max_dd_63d": max_dd_63d,
                "rsi_14": rsi_14,
                "vol_ratio_21_63": vol_ratio_21_63,
            }
        )
        # Drop tickers missing current price or 252d return
        feats = feats.dropna(subset=["ret_252d", "vol_63d"])
        return feats

    @staticmethod
    def build_feature_panel(
        prices_df: pd.DataFrame,
        volumes_df: Optional[pd.DataFrame] = None,
        horizon_days: int = 63,
        step_days: int = 21,
    ) -> pd.DataFrame:
        """Build multi-snapshot panel with strictly causal features and forward excess returns."""
        dates = prices_df.index
        rows: List[pd.DataFrame] = []

        for idx in range(252, len(dates) - horizon_days, step_days):
            feat_df = ReturnForecaster.compute_features_at_date(prices_df, volumes_df, idx)
            p_now = prices_df.iloc[idx, :]
            p_fwd = prices_df.iloc[idx + horizon_days, :]
            fwd_log_ret = np.log(p_fwd / p_now)
            fwd_excess = fwd_log_ret - fwd_log_ret.mean()

            feat_df = feat_df.copy()
            feat_df["y_fwd"] = fwd_excess.reindex(feat_df.index)
            feat_df["as_of_date"] = dates[idx]
            feat_df["target_date"] = dates[idx + horizon_days]
            feat_df["ticker"] = feat_df.index
            feat_df = feat_df.dropna(subset=["y_fwd"])
            rows.append(feat_df.reset_index(drop=True))

        if not rows:
            return pd.DataFrame(columns=RETURN_FEATURE_COLS + ["y_fwd", "as_of_date", "target_date", "ticker"])
        return pd.concat(rows, ignore_index=True)

    def fit(self, train_df: pd.DataFrame) -> "ReturnForecaster":
        X = train_df[RETURN_FEATURE_COLS]
        y = train_df["y_fwd"].astype(float).values
        q_lo, q_hi = np.nanpercentile(y, [1.0, 99.0])
        y_clipped = np.clip(y, q_lo, q_hi)
        self.pipeline.fit(X, y_clipped)
        self.is_fitted = True
        return self

    def predict_daily_mu(
        self,
        features_today: pd.DataFrame,
        horizon_days: int = 63,
    ) -> pd.Series:
        """Predict expected daily log-return per ticker."""
        if not self.is_fitted:
            raise RuntimeError("ReturnForecaster must be fitted before prediction.")
        preds = self.pipeline.predict(features_today[RETURN_FEATURE_COLS])
        daily_preds = preds / float(horizon_days)
        return pd.Series(daily_preds, index=features_today.index, dtype=float)


class CreditRatingModel:
    """Evaluates ML credit-rating models using GroupKFold grouped by Ticker (zero leakage)."""

    @staticmethod
    def evaluate_cv(
        ratings_df: pd.DataFrame,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run 5-fold GroupKFold CV for credit score regression and IG binary classification."""
        df = ratings_df.dropna(subset=["rating_score", "Binary Rating", "Ticker"]).copy()
        feature_cols = [c for c in FINANCIAL_RATIO_COLS if c in df.columns]
        X = df[feature_cols].astype(float)
        y_reg = df["rating_score"].astype(float).values
        y_cls = df["Binary Rating"].astype(int).values
        groups = df["Ticker"].astype(str).values

        gkf = GroupKFold(n_splits=n_splits)

        oof_ridge = np.zeros(len(df))
        oof_rf_reg = np.zeros(len(df))
        oof_rf_prob = np.zeros(len(df))
        importances_list: List[np.ndarray] = []

        for train_idx, val_idx in gkf.split(X, y_reg, groups=groups):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]

            ridge = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=10.0)),
                ]
            )
            ridge.fit(X_tr, y_reg[train_idx])
            oof_ridge[val_idx] = ridge.predict(X_va)

            rf_reg = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=150,
                            max_depth=10,
                            min_samples_leaf=5,
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            rf_reg.fit(X_tr, y_reg[train_idx])
            oof_rf_reg[val_idx] = rf_reg.predict(X_va)
            importances_list.append(rf_reg.named_steps["model"].feature_importances_)

            rf_cls = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=150,
                            max_depth=10,
                            min_samples_leaf=5,
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            rf_cls.fit(X_tr, y_cls[train_idx])
            oof_rf_prob[val_idx] = rf_cls.predict_proba(X_va)[:, 1]

        oof_rf_pred = (oof_rf_prob >= 0.5).astype(int)

        cv_rows = [
            {
                "Task": "Regression (1-22 Score)",
                "Model": "Ridge Regression",
                "Metric_1_Name": "MAE (notches)",
                "Metric_1_Val": float(mean_absolute_error(y_reg, oof_ridge)),
                "Metric_2_Name": "R2",
                "Metric_2_Val": float(r2_score(y_reg, oof_ridge)),
            },
            {
                "Task": "Regression (1-22 Score)",
                "Model": "RandomForestRegressor",
                "Metric_1_Name": "MAE (notches)",
                "Metric_1_Val": float(mean_absolute_error(y_reg, oof_rf_reg)),
                "Metric_2_Name": "R2",
                "Metric_2_Val": float(r2_score(y_reg, oof_rf_reg)),
            },
            {
                "Task": "Classification (IG vs HY)",
                "Model": "RandomForestClassifier",
                "Metric_1_Name": "ROC-AUC",
                "Metric_1_Val": float(roc_auc_score(y_cls, oof_rf_prob)),
                "Metric_2_Name": "Accuracy / F1",
                "Metric_2_Val": float(accuracy_score(y_cls, oof_rf_pred)),
                "Extra_F1": float(f1_score(y_cls, oof_rf_pred)),
            },
        ]

        mean_imp = np.mean(importances_list, axis=0)
        imp_df = (
            pd.DataFrame({"Feature": feature_cols, "Importance": mean_imp})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        return pd.DataFrame(cv_rows), imp_df
