"""
graph_builder.py  –  Synthetic money-mule transfer graph generator
===================================================================
Generates a directed transfer graph with injected mule rings.

Graph topology
--------------
* N_ACCOUNTS nodes; each is a bank account.
* Directed edges = money transfers (amount, count).
* A separate undirected device-sharing graph connects accounts
  that have ever used the same device (or IP proxy).
* Mule rings: N_MULE_RINGS groups of 8-15 accounts each.
  Ring accounts share one "mule device" and exhibit:
    - Circular chain transfers  (placement → layering)
    - Fan-in from external legit accounts (placement)
    - Fan-out to external legit accounts (integration)

Usage
-----
    from src.graph_builder import GraphConfig, generate_transfer_graph
    G_transfer, G_device, accounts_df, transfers_df = generate_transfer_graph()
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class GraphConfig:
    n_accounts: int = 2_000
    n_devices: int = 1_500       # device pool for legit accounts
    n_mule_rings: int = 10
    ring_size_min: int = 8
    ring_size_max: int = 15
    n_legit_transfers: int = 8_000
    seed: int = 42


def generate_transfer_graph(
    cfg: GraphConfig | None = None,
) -> Tuple[nx.DiGraph, nx.Graph, pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic transfer graph with injected mule rings.

    Returns
    -------
    G_transfer   : nx.DiGraph  — directed, edge attrs: amount, count, is_mule_edge
    G_device     : nx.Graph    — undirected device-sharing co-occurrence
    accounts_df  : pd.DataFrame
    transfers_df : pd.DataFrame — raw transfer list (src, dst, amount, is_mule_edge)
    """
    if cfg is None:
        cfg = GraphConfig()

    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_accounts

    # ── Account table ──────────────────────────────────────────────
    accounts = pd.DataFrame({
        "account_id":       [f"acc_{i:04d}" for i in range(n)],
        "account_age_days": rng.integers(10, 1_825, n),
        "initial_balance":  np.round(rng.lognormal(8.0, 1.5, n), 2),
        "country":          rng.choice(
            ["US", "UK", "NG", "GH", "CN"],
            n,
            p=[0.40, 0.20, 0.15, 0.10, 0.15],
        ),
        "account_type": rng.choice(["personal", "business"], n, p=[0.80, 0.20]),
        "is_mule":      False,
    })
    acc_ids: List[str] = accounts["account_id"].tolist()

    # ── Assign devices to accounts ─────────────────────────────────
    # Legit accounts: 1 or 2 devices drawn from a large pool.
    device_assignments: Dict[str, List[str]] = {}
    for acc in acc_ids:
        k = int(rng.choice([1, 2], p=[0.75, 0.25]))
        device_assignments[acc] = [
            f"dev_{rng.integers(0, cfg.n_devices):04d}" for _ in range(k)
        ]

    # ── Inject mule rings ──────────────────────────────────────────
    all_indices = list(range(n))
    rng.shuffle(all_indices)
    idx = 0
    mule_rings: List[List[str]] = []
    mule_account_ids: set = set()

    for ring_num in range(cfg.n_mule_rings):
        ring_size = int(rng.integers(cfg.ring_size_min, cfg.ring_size_max + 1))
        if idx + ring_size > n:
            break
        ring_accs = [f"acc_{all_indices[idx + j]:04d}" for j in range(ring_size)]
        mule_rings.append(ring_accs)
        for a in ring_accs:
            mule_account_ids.add(a)
        # All ring members share exactly one dedicated "mule device"
        shared_dev = f"mule_dev_{ring_num:03d}"
        for a in ring_accs:
            device_assignments[a] = [shared_dev]
        idx += ring_size

    accounts["is_mule"] = accounts["account_id"].isin(mule_account_ids)
    legit_accs: List[str] = [a for a in acc_ids if a not in mule_account_ids]

    # ── Build directed transfer graph ──────────────────────────────
    G_transfer: nx.DiGraph = nx.DiGraph()
    G_transfer.add_nodes_from(acc_ids)

    transfers: List[dict] = []

    # Legitimate transfers (random pairings among legit accounts)
    for _ in range(cfg.n_legit_transfers):
        src, dst = rng.choice(legit_accs, size=2, replace=False)
        amount = float(rng.lognormal(4.0, 1.5))
        transfers.append(
            {"src": src, "dst": dst, "amount": amount, "is_mule_edge": False}
        )

    # Mule ring transfers
    for ring in mule_rings:
        # Circular chain: ring[0]→ring[1]→…→ring[-1]→ring[0]
        for i, src in enumerate(ring):
            dst = ring[(i + 1) % len(ring)]
            for _ in range(int(rng.integers(3, 8))):
                amount = float(rng.lognormal(5.0, 0.4))   # higher & tighter
                transfers.append(
                    {"src": src, "dst": dst, "amount": amount, "is_mule_edge": True}
                )

        # Fan-in: external legit → entry mule (placement / structuring)
        entry = ring[0]
        for _ in range(int(rng.integers(5, 12))):
            ext = str(rng.choice(legit_accs))
            amount = float(rng.lognormal(4.5, 0.6))
            transfers.append(
                {"src": ext, "dst": entry, "amount": amount, "is_mule_edge": False}
            )

        # Fan-out: exit mule → external legit (integration)
        exit_ = ring[-1]
        for _ in range(int(rng.integers(5, 12))):
            ext = str(rng.choice(legit_accs))
            amount = float(rng.lognormal(4.5, 0.6))
            transfers.append(
                {"src": exit_, "dst": ext, "amount": amount, "is_mule_edge": False}
            )

    # Aggregate multi-edges into single weighted edges
    for t in transfers:
        src, dst = t["src"], t["dst"]
        if G_transfer.has_edge(src, dst):
            G_transfer[src][dst]["amount"] += t["amount"]
            G_transfer[src][dst]["count"]  += 1
        else:
            G_transfer.add_edge(
                src, dst,
                amount=t["amount"],
                count=1,
                is_mule_edge=t["is_mule_edge"],
            )

    transfers_df = pd.DataFrame(transfers)

    # ── Build undirected device-sharing graph ──────────────────────
    G_device: nx.Graph = nx.Graph()
    G_device.add_nodes_from(acc_ids)

    dev_to_accs: Dict[str, List[str]] = {}
    for acc, devs in device_assignments.items():
        for dev in devs:
            dev_to_accs.setdefault(dev, []).append(acc)

    for dev, accs in dev_to_accs.items():
        for i in range(len(accs)):
            for j in range(i + 1, len(accs)):
                G_device.add_edge(accs[i], accs[j], device=dev)

    return G_transfer, G_device, accounts, transfers_df
