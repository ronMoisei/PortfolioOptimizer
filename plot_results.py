from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from model.portfolio_model import PortfolioModel


def plot_equity_and_drawdown(equity_df: pd.DataFrame, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    palette = ["tab:gray", "tab:red", "tab:purple", "tab:blue", "tab:green", "tab:orange"]
    for col, color in zip(equity_df.columns, palette):
        ls = "--" if "Equal-Weight" in col or "Thesis" in col else "-"
        lw = 2.1 if ("HRP" in col or "ML" in col) else 1.5
        ax1.plot(equity_df.index, equity_df[col], label=col, color=color, linestyle=ls, linewidth=lw)

        dd = (equity_df[col] / equity_df[col].cummax() - 1.0) * 100.0
        ax2.plot(equity_df.index, dd, color=color, linestyle=ls, linewidth=1.3, alpha=0.88)

    ax1.set_title("Walk-Forward Out-of-Sample Equity Curves ($10,000 Initial, 10 bps TC)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2, framealpha=0.92)

    ax2.set_ylabel("Drawdown (%)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_risk_return(summary_df: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    palette = ["tab:gray", "tab:red", "tab:purple", "tab:blue", "tab:green", "tab:orange"]

    vols = summary_df["Ann_Vol"] * 100.0
    cagrs = summary_df["CAGR"] * 100.0
    sharpes = summary_df["Sharpe"]

    offsets = {
        "Equal-Weight S&P 500": (10, 12),
        "ML Ridge + Ledoit-Wolf + MV": (10, 10),
        "Graph + Ledoit-Wolf + HRP": (10, 14),
        "Graph + Ledoit-Wolf + MinVol": (10, -26),
        "Thesis Baseline (Hist + Diag + MV)": (10, 12),
        "ML GBM + Ledoit-Wolf + MV": (-155, -26),
    }

    for idx, row in summary_df.iterrows():
        c = palette[idx % len(palette)]
        ax.scatter(row["Ann_Vol"] * 100.0, row["CAGR"] * 100.0, s=150, color=c, edgecolors="black", zorder=4)
        dx, dy = offsets.get(row["Strategy"], (8, 10))
        ax.annotate(
            f"{row['Strategy']}\n(Sharpe {row['Sharpe']:.2f})",
            (row["Ann_Vol"] * 100.0, row["CAGR"] * 100.0),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if ("HRP" in row["Strategy"] or "ML" in row["Strategy"]) else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, alpha=0.90),
            arrowprops=dict(arrowstyle="-", color=c, alpha=0.6, lw=0.8),
        )

    ax.set_xlim(max(0.0, vols.min() - 2.0), vols.max() + 5.5)
    ax.set_ylim(cagrs.min() - 2.5, cagrs.max() + 2.8)
    ax.set_title("Out-of-Sample Risk vs. Return (2014–2018 Quarterly Rebalance)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Annualized Volatility (%)", fontsize=11)
    ax.set_ylabel("CAGR (%)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_correlation_network(out_path: str) -> None:
    model = PortfolioModel()
    model.load_data()
    model.estimate_risk(lookback_days=252, shrink_method="ledoit_wolf")
    model.build_reduced_universe(tau=0.35, k=8, max_size=80)
    subset, _, _ = model.optimize_portfolio(profile="balanced", weights_mode="hrp", k_override=20)
    selected_set = set(subset or [])

    G = model.current_graph
    if G is None or G.number_of_nodes() == 0:
        return

    # Include all selected portfolio nodes plus top-degree context nodes
    selected_in_g = [n for n in selected_set if n in G]
    context_nodes = [n for n, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True) if n not in selected_set][:45]
    nodes_keep = selected_in_g + context_nodes
    subG = G.subgraph(nodes_keep).copy()
    pos = nx.spring_layout(subG, seed=42, k=0.48)

    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    edges = subG.edges(data=True)
    weights = [0.6 + 2.0 * d.get("weight", 0.3) for _, _, d in edges]
    nx.draw_networkx_edges(subG, pos, ax=ax, width=weights, alpha=0.22, edge_color="slategray")

    other_nodes = [n for n in subG.nodes() if n not in selected_set]
    sel_nodes = [n for n in subG.nodes() if n in selected_set]

    nx.draw_networkx_nodes(subG, pos, nodelist=other_nodes, ax=ax, node_size=140, node_color="lightgray", edgecolors="gray", label="Filtered Universe")
    nx.draw_networkx_nodes(subG, pos, nodelist=sel_nodes, ax=ax, node_size=320, node_color="tab:blue", edgecolors="black", label="Selected HRP Portfolio (K=20)")

    labels = {n: n for n in sel_nodes}
    nx.draw_networkx_labels(subG, pos, labels=labels, ax=ax, font_size=7.5, font_weight="bold", font_color="black")

    ax.set_title("Filtered S&P 500 Correlation Network & Diversified Portfolio Selection", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.92)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ml_diagnostics(imp_df: pd.DataFrame, ic_df: pd.DataFrame, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    top_imp = imp_df.head(10).iloc[::-1]
    ax1.barh(top_imp["Feature"], top_imp["Importance"], color="teal", edgecolor="black", alpha=0.88)
    ax1.set_title("Top 10 Financial Ratios (Credit Rating RF)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Mean Gini Importance (5-Fold GroupKFold)", fontsize=10.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    x = np.arange(len(ic_df))
    w = 0.36
    ax2.bar(x - w / 2, ic_df["Ridge_Rank_IC"], width=w, label=f"Ridge (mean={ic_df['Ridge_Rank_IC'].mean():.3f})", color="tab:green", alpha=0.88)
    ax2.bar(x + w / 2, ic_df["GBM_Rank_IC"], width=w, label=f"HistGBM (mean={ic_df['GBM_Rank_IC'].mean():.3f})", color="tab:orange", alpha=0.88)
    ax2.axhline(0.0, color="black", linewidth=0.9, linestyle=":")
    ax2.set_xticks(x[::2])
    ax2.set_xticklabels(ic_df["Rebalance_Date"].iloc[::2], rotation=30, ha="right", fontsize=8.5)
    ax2.set_title("Walk-Forward Out-of-Sample Spearman Rank IC", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Spearman Rank IC", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    os.makedirs("assets", exist_ok=True)
    equity_df = pd.read_csv(os.path.join("results", "backtest_equity_curves.csv"), index_col="Date", parse_dates=True)
    summary_df = pd.read_csv(os.path.join("results", "backtest_summary.csv"))
    imp_df = pd.read_csv(os.path.join("results", "credit_feature_importance.csv"))
    ic_df = pd.read_csv(os.path.join("results", "ml_return_ic.csv"))

    plot_equity_and_drawdown(equity_df, os.path.join("assets", "backtest_equity_curves.png"))
    plot_risk_return(summary_df, os.path.join("assets", "risk_return_frontier.png"))
    plot_correlation_network(os.path.join("assets", "correlation_network.png"))
    plot_ml_diagnostics(imp_df, ic_df, os.path.join("assets", "ml_diagnostics.png"))
    print("Generated all 4 plots in assets/.")


if __name__ == "__main__":
    main()
