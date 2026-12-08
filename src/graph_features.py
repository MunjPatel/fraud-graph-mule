"""
graph_features.py  –  Account-level graph feature extraction
=============================================================
Derives two classes of features:

Account-only
~~~~~~~~~~~~
Transfer counts, amounts, net flow — statistics a fraud team could
compute from a standard transaction ledger without any graph library.

Graph-derived
~~~~~~~~~~~~~
Features that require the graph structure:

  Transfer graph (directed):
    - in_degree / out_degree: raw fan-in / fan-out
    - pagerank: risk propagation — accounts receiving from many
      high-PageRank senders get elevated scores
    - weighted_in_degree: total $ received (structuring proxy)
    - is_fan_in / is_fan_out: 90th-pct binary flags

  Device-sharing graph (undirected connected components):
    - device_component_id: which community the account belongs to
    - device_component_size: size of that community
    - is_large_device_cluster: 95th-pct binary flag
      (mule ring members all share one device → large component)
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import networkx as nx


def compute_graph_features(
    G_transfer: nx.DiGraph,
    G_device: nx.Graph,
    accounts: pd.DataFrame,
    transfers_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return *accounts* DataFrame enriched with account-level and graph features.

    Parameters
    ----------
    G_transfer   : directed transfer graph
    G_device     : undirected device-sharing graph
    accounts     : base account table (must contain 'account_id', 'is_mule')
    transfers_df : raw transfer list (src, dst, amount columns)

    Returns
    -------
    DataFrame with both account-only and graph feature columns, indexed 0..N-1.
    """
    df = accounts.copy()
    acc_ids: List[str] = df["account_id"].tolist()

    # ── Account-level transfer stats (no graph needed) ─────────────
    out_stats = (
        transfers_df.groupby("src")["amount"]
        .agg(n_sent="count", total_sent="sum", avg_sent="mean")
        .rename_axis("account_id")
        .reindex(acc_ids, fill_value=0.0)
    )
    in_stats = (
        transfers_df.groupby("dst")["amount"]
        .agg(n_received="count", total_received="sum", avg_received="mean")
        .rename_axis("account_id")
        .reindex(acc_ids, fill_value=0.0)
    )

    df = df.set_index("account_id")
    df = df.join(out_stats).join(in_stats)

    df["net_flow"]    = df["total_received"] - df["total_sent"]
    df["total_volume"] = df["total_received"] + df["total_sent"]
    # +1 smoothing so zero-degree accounts don't blow up
    df["out_in_ratio"] = (df["n_sent"] + 1.0) / (df["n_received"] + 1.0)

    # ── Graph features: directed transfer graph ────────────────────
    out_deg: Dict[str, int] = dict(G_transfer.out_degree())
    in_deg:  Dict[str, int] = dict(G_transfer.in_degree())
    df["out_degree"] = pd.Series(out_deg, dtype=int).reindex(acc_ids, fill_value=0)
    df["in_degree"]  = pd.Series(in_deg,  dtype=int).reindex(acc_ids, fill_value=0)

    # PageRank on directed transfer graph
    pr: Dict[str, float] = nx.pagerank(G_transfer, alpha=0.85, max_iter=300)
    baseline_pr = 1.0 / len(acc_ids)
    df["pagerank"] = pd.Series(pr).reindex(acc_ids, fill_value=baseline_pr)

    # Weighted in-degree: sum of amounts received
    w_in: Dict[str, float] = {a: 0.0 for a in acc_ids}
    for _u, v, data in G_transfer.edges(data=True):
        if v in w_in:
            w_in[v] += data.get("amount", 0.0)
    df["weighted_in_degree"] = pd.Series(w_in).reindex(acc_ids, fill_value=0.0)

    # Binary flags using percentile thresholds
    p90_in  = float(np.percentile(df["in_degree"].values,  90))
    p90_out = float(np.percentile(df["out_degree"].values, 90))
    p95_pr  = float(np.percentile(df["pagerank"].values,   95))

    df["is_fan_in"]       = (df["in_degree"]  >= max(5.0, p90_in)).astype(int)
    df["is_fan_out"]      = (df["out_degree"] >= max(5.0, p90_out)).astype(int)
    df["is_high_pagerank"] = (df["pagerank"]  >= p95_pr).astype(int)

    # ── Graph features: device-sharing connected components ────────
    components = list(nx.connected_components(G_device))
    comp_id_map:   Dict[str, int] = {}
    comp_size_map: Dict[str, int] = {}
    for comp_idx, comp in enumerate(components):
        for acc in comp:
            comp_id_map[acc]   = comp_idx
            comp_size_map[acc] = len(comp)

    df["device_component_id"]   = (
        pd.Series(comp_id_map).reindex(acc_ids, fill_value=-1).astype(int)
    )
    df["device_component_size"] = (
        pd.Series(comp_size_map).reindex(acc_ids, fill_value=1).astype(int)
    )

    p95_comp = float(np.percentile(list(comp_size_map.values()), 95))
    df["is_large_device_cluster"] = (
        df["device_component_size"] >= max(5.0, p95_comp)
    ).astype(int)

    # ── Encode categoricals for ML ─────────────────────────────────
    df["country_code"]   = df["country"].astype("category").cat.codes
    df["acct_type_code"] = df["account_type"].astype("category").cat.codes

    return df.reset_index()
