from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd


class GraphBuilder:
    """Constructs correlation distance matrices, k-NN filtered networks, and graph metrics."""

    @staticmethod
    def build_distance_matrix(
        rho: pd.DataFrame,
        signed: bool = False,
        hrp: bool = False,
    ) -> pd.DataFrame:
        """Convert correlation matrix rho into a zero-diagonal distance matrix."""
        if rho is None or rho.empty:
            raise ValueError("rho is empty.")

        if hrp:
            d_values = np.sqrt(np.clip(0.5 * (1.0 - rho.to_numpy()), 0.0, 1.0))
        elif signed:
            d_values = (1.0 - rho.to_numpy()) / 2.0
        else:
            d_values = 1.0 - np.abs(rho.to_numpy())

        d_values = np.array(d_values, dtype=float, copy=True)
        np.fill_diagonal(d_values, 0.0)
        return pd.DataFrame(d_values, index=rho.index, columns=rho.columns)

    @staticmethod
    def knn_filter(
        distance: pd.DataFrame,
        k: int,
        symmetric: bool = True,
    ) -> pd.DataFrame:
        """Keep only the k smallest off-diagonal distances per row using vectorized selection."""
        if distance is None or distance.empty:
            raise ValueError("distance is empty.")
        if k <= 0:
            raise ValueError("k must be > 0.")

        n = distance.shape[0]
        if k >= n:
            d_vals = distance.to_numpy(dtype=float, copy=True)
            np.fill_diagonal(d_vals, 0.0)
            return pd.DataFrame(d_vals, index=distance.index, columns=distance.columns)

        vals = distance.values.astype(float).copy()
        np.fill_diagonal(vals, np.inf)

        out = np.full((n, n), np.inf, dtype=float)
        # argpartition gives the k smallest indices per row in O(n)
        idx = np.argpartition(vals, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        out[rows, idx] = vals[rows, idx]

        if symmetric:
            out = np.minimum(out, out.T)

        np.fill_diagonal(out, 0.0)
        return pd.DataFrame(out, index=distance.index, columns=distance.columns)

    @staticmethod
    def build_filtered_graph(
        rho: pd.DataFrame,
        tau: Optional[float] = None,
        k: Optional[int] = None,
        signed: bool = False,
    ) -> Tuple[nx.Graph, pd.DataFrame, pd.DataFrame]:
        """Build threshold/k-NN filtered NetworkX correlation graph and adjacency matrix."""
        if rho is None or rho.empty:
            raise ValueError("rho is empty.")

        dist = GraphBuilder.build_distance_matrix(rho, signed=signed)
        abs_rho_vals = np.abs(rho.to_numpy(dtype=float))
        np.fill_diagonal(abs_rho_vals, 0.0)

        if tau is not None:
            if not (0.0 <= tau <= 1.0):
                raise ValueError("tau must be in [0, 1].")
            dist_vals = dist.to_numpy(dtype=float, copy=True)
            dist_vals[abs_rho_vals < tau] = np.inf
            dist = pd.DataFrame(dist_vals, index=dist.index, columns=dist.columns)

        dist_knn = GraphBuilder.knn_filter(dist, k=k, symmetric=True) if k is not None else dist

        adj_vals = abs_rho_vals.copy()
        adj_vals[~np.isfinite(dist_knn.to_numpy())] = 0.0
        np.fill_diagonal(adj_vals, 0.0)
        adj = pd.DataFrame(adj_vals, index=rho.index, columns=rho.columns)

        G = nx.Graph()
        G.add_nodes_from(adj.index)

        cols = list(adj.columns)
        adj_vals = adj.values
        rho_vals = rho.values
        n = len(cols)
        for i in range(n):
            for j in range(i + 1, n):
                w = float(adj_vals[i, j])
                if w > 0.0:
                    G.add_edge(cols[i], cols[j], weight=w, corr=float(rho_vals[i, j]))

        return G, adj, dist_knn

    @staticmethod
    def analyze_graph(G: nx.Graph) -> Dict[str, Any]:
        """Compute summary network statistics, communities, and top central nodes."""
        if G is None or G.number_of_nodes() == 0:
            return {"n_nodes": 0, "n_edges": 0, "n_components": 0, "n_communities": 0, "top_central": []}

        components = sorted(nx.connected_components(G), key=len, reverse=True)
        communities = (
            list(nx.community.greedy_modularity_communities(G, weight="weight"))
            if G.number_of_edges() > 0
            else components
        )
        centrality = nx.degree_centrality(G)
        top_central = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "n_components": len(components),
            "n_communities": len(communities),
            "top_central": top_central,
        }
