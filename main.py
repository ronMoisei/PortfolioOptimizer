from __future__ import annotations

import argparse
import os

from database.dao import DAO
from model.backtest import run_walk_forward_backtest
from model.ml_models import CreditRatingModel, ReturnForecaster
from model.portfolio_model import PortfolioModel


def cmd_optimize(args: argparse.Namespace) -> None:
    model = PortfolioModel()
    model.load_data()

    mu_override = None
    if args.method == "ml_mv":
        panel = ReturnForecaster.build_feature_panel(model.prices_df, model.volumes_df, horizon_days=63, step_days=21)
        feats_today = ReturnForecaster.compute_features_at_date(
            model.prices_df, model.volumes_df, len(model.prices_df) - 1
        )
        forecaster = ReturnForecaster(model_type="ridge").fit(panel)
        mu_override = forecaster.predict_daily_mu(feats_today, horizon_days=63)
        weights_mode = "mv"
    else:
        weights_mode = args.method

    model.estimate_risk(lookback_days=252, shrink_method="ledoit_wolf", mu_override=mu_override)
    model.build_reduced_universe(tau=0.30, k=10, max_size=120)
    subset, weights, score = model.optimize_portfolio(
        profile=args.profile,
        weights_mode=weights_mode,
        k_override=args.k,
        use_reduced_universe=True,
    )

    if not subset:
        print("No feasible portfolio found under the current constraints.")
        return

    print(f"\nProfile: {args.profile} | Method: {args.method} | Selected K={len(subset)} | Score={score:.4f}")
    for ticker, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        st = model.stocks.get(ticker)
        sec = st.sector if st and st.sector else "Unrated/NA"
        rs = f"{st.rating_score:.0f}" if st and st.rating_score is not None else "N/A"
        print(f"  {ticker:5s} | weight={w:6.2%} | sector={sec:12s} | rating={rs}")


def cmd_backtest(args: argparse.Namespace) -> None:
    summary_df, _, ic_df = run_walk_forward_backtest(
        k=args.k,
        lookback_days=args.lookback_days,
        rebalance_days=args.rebalance_days,
        tc_bps=args.tc_bps,
        results_dir=args.results_dir,
    )
    print("\n=== Walk-Forward Backtest Summary (Net of Transaction Costs) ===")
    print(summary_df.to_string(index=False))
    if not ic_df.empty:
        print(
            f"\nMean Rank IC | Ridge={ic_df['Ridge_Rank_IC'].mean():.4f} | "
            f"GBM={ic_df['GBM_Rank_IC'].mean():.4f}"
        )


def cmd_credit_eval(args: argparse.Namespace) -> None:
    os.makedirs(args.results_dir, exist_ok=True)
    dao = DAO()
    ratings_df = dao.get_ratings_df()
    cv_df, imp_df = CreditRatingModel.evaluate_cv(ratings_df, n_splits=5)
    cv_df.to_csv(os.path.join(args.results_dir, "credit_rating_cv.csv"), index=False)
    imp_df.to_csv(os.path.join(args.results_dir, "credit_feature_importance.csv"), index=False)
    print("\n=== Credit Rating GroupKFold (5-Fold by Ticker) CV ===")
    print(cv_df.to_string(index=False))
    print("\nTop 8 Financial Ratios:")
    print(imp_df.head(8).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Graph & ML Portfolio Optimizer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_opt = sub.add_parser("optimize", help="Optimize a portfolio on the latest market snapshot")
    p_opt.add_argument("--profile", choices=["conservative", "balanced", "aggressive"], default="balanced")
    p_opt.add_argument("--method", choices=["eq", "min_vol", "mv", "hrp", "ml_mv"], default="hrp")
    p_opt.add_argument("--k", type=int, default=None)
    p_opt.set_defaults(func=cmd_optimize)

    p_bt = sub.add_parser("backtest", help="Run causal walk-forward quarterly backtest")
    p_bt.add_argument("--k", type=int, default=20)
    p_bt.add_argument("--lookback-days", type=int, default=252)
    p_bt.add_argument("--rebalance-days", type=int, default=63)
    p_bt.add_argument("--tc-bps", type=float, default=10.0)
    p_bt.add_argument("--results-dir", type=str, default="results")
    p_bt.set_defaults(func=cmd_backtest)

    p_cr = sub.add_parser("credit-eval", help="Evaluate GroupKFold ML credit rating models")
    p_cr.add_argument("--results-dir", type=str, default="results")
    p_cr.set_defaults(func=cmd_credit_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
