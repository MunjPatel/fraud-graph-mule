"""
dashboard.py  –  Streamlit Graph Mule Detection Dashboard
==========================================================
Launch:
    streamlit run app/dashboard.py

Tabs
----
  1. Overview      – summary statistics and mule ring breakdown
  2. Graph View    – sampled subgraph (Plotly scatter network)
  3. Distributions – feature histograms: mule vs legitimate
  4. Model Compare – PR curves and Precision@K bar chart
  5. Feature Importance – ranked bar chart for Account+Graph model
"""
from __future__ import annotations

import os
import sys

# Path setup (allow running from any cwd)
_HERE         = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
_PROJECTS_ROOT = os.path.dirname(os.path.dirname(_PROJECT_ROOT))
for p in [_PROJECT_ROOT, _PROJECTS_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src.graph_builder  import GraphConfig, generate_transfer_graph
from src.graph_features import compute_graph_features
from src.mule_detector  import train_and_compare, GRAPH_FEATURES

try:
    from shared.plot_theme import COLORS
except ImportError:
    COLORS = {
        "bg": "#0f1419", "panel": "#1a2332", "text": "#e7ecf3",
        "muted": "#8b9bb4", "accent": "#2dd4bf", "accent2": "#38bdf8",
        "warn": "#f59e0b", "danger": "#f87171", "good": "#34d399",
        "grid": "#243044",
    }

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Fraud Graph Mule Detection",
    page_icon="🕸️",
    layout="wide",
)

st.markdown(
    f"""
    <style>
    .main {{ background-color: {COLORS["bg"]}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 24px; }}
    .stTabs [data-baseweb="tab"] {{
        color: {COLORS["muted"]};
        font-size: 14px;
    }}
    .stTabs [aria-selected="true"] {{
        color: {COLORS["accent"]};
    }}
    h1, h2, h3, h4 {{ color: {COLORS["text"]}; }}
    .metric-label {{ color: {COLORS["muted"]}; font-size: 13px; }}
    .metric-value {{ color: {COLORS["accent"]}; font-size: 28px; font-weight: 700; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Cached data loading
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Building transfer graph…")
def load_data():
    cfg = GraphConfig(
        n_accounts=2_000,
        n_devices=1_500,
        n_mule_rings=10,
        ring_size_min=8,
        ring_size_max=15,
        n_legit_transfers=8_000,
        seed=42,
    )
    G_transfer, G_device, accounts, transfers_df = generate_transfer_graph(cfg)
    df_feat = compute_graph_features(G_transfer, G_device, accounts, transfers_df)
    return G_transfer, G_device, df_feat, transfers_df, cfg


@st.cache_data(show_spinner="Training models…")
def load_models(_df_feat):
    return train_and_compare(_df_feat, test_size=0.30, seed=42, k=100)


G_transfer, G_device, df_feat, transfers_df, cfg = load_data()
result = load_models(df_feat)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.title("🕸️ Fraud Graph Mule Detection")
st.markdown(
    "Network/graph analysis of money-mule rings — comparing account-only vs "
    "account+graph features for mule detection."
)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab_overview, tab_graph, tab_dist, tab_model, tab_fi = st.tabs([
    "📊 Overview",
    "🕸️ Graph View",
    "📈 Distributions",
    "🎯 Model Comparison",
    "🔑 Feature Importance",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

with tab_overview:
    n_mules = int(df_feat["is_mule"].sum())
    n_total = len(df_feat)
    mule_pct = n_mules / n_total * 100

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accounts",         f"{n_total:,}")
    col2.metric("Mule Accounts",    f"{n_mules:,}")
    col3.metric("Mule Prevalence",  f"{mule_pct:.1f}%")
    col4.metric("Transfers",        f"{len(transfers_df):,}")
    col5.metric("Mule Rings",       f"{cfg.n_mule_rings}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    # Graph stats
    with c1:
        st.subheader("Graph Statistics")
        graph_stats = {
            "Transfer graph nodes":  G_transfer.number_of_nodes(),
            "Transfer graph edges":  G_transfer.number_of_edges(),
            "Device-sharing edges":  G_device.number_of_edges(),
            "Device communities":    nx.number_connected_components(G_device),
            "Largest community":     max(len(c) for c in nx.connected_components(G_device)),
        }
        st.dataframe(
            pd.DataFrame(graph_stats.items(), columns=["Metric", "Value"]),
            use_container_width=True,
            hide_index=True,
        )

    # Model headline
    with c2:
        st.subheader("Model Headline Metrics")
        a = result.account_only
        b = result.account_plus_graph
        metrics_df = pd.DataFrame([a.to_dict(), b.to_dict()])
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.success(
            f"Graph features deliver **+{result.pr_auc_lift_pct:.1f}% PR-AUC** "
            f"and **+{result.precision_at_k_lift_pp:.1f}pp Precision@100**."
        )

    st.markdown("---")
    st.subheader("Feature Summary (Mule vs Legit)")
    display_cols = [
        "is_mule", "in_degree", "out_degree", "pagerank",
        "device_component_size", "n_sent", "n_received", "total_volume",
    ]
    summary = (
        df_feat[display_cols]
        .groupby("is_mule")
        .agg(["mean", "median"])
        .round(4)
    )
    st.dataframe(summary, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — GRAPH VIEW
# ══════════════════════════════════════════════════════════════════════════════

with tab_graph:
    st.subheader("Transfer Graph — Sampled Subgraph")
    st.markdown(
        "Showing a sample of the graph. **Red nodes** = mule accounts. "
        "Node size ∝ PageRank. Layout computed with spring layout."
    )

    n_sample = st.slider("Sample size (nodes)", 50, 300, 150, step=25)
    seed_layout = st.number_input("Layout seed", value=7, min_value=0, max_value=99)

    # Sample: include all mule nodes + random legit nodes
    mule_nodes  = df_feat[df_feat["is_mule"]]["account_id"].tolist()
    legit_nodes = df_feat[~df_feat["is_mule"]]["account_id"].tolist()

    rng_s = np.random.default_rng(42)
    n_legit_sample = max(0, n_sample - len(mule_nodes))
    sampled_legit  = list(rng_s.choice(legit_nodes, size=min(n_legit_sample, len(legit_nodes)), replace=False))
    sampled_nodes  = set(mule_nodes + sampled_legit)

    sub_G = G_transfer.subgraph(sampled_nodes)
    pos   = nx.spring_layout(sub_G, seed=int(seed_layout), k=0.5)

    # Build Plotly figure
    edge_x, edge_y = [], []
    for u, v in sub_G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(width=0.5, color=COLORS["grid"]),
        hoverinfo="none",
    )

    node_x, node_y, node_color, node_size, node_text = [], [], [], [], []
    pr_vals   = dict(zip(df_feat["account_id"], df_feat["pagerank"]))
    is_mule_m = dict(zip(df_feat["account_id"], df_feat["is_mule"]))

    for node in sub_G.nodes():
        x, y = pos[node]
        node_x.append(x); node_y.append(y)
        node_color.append(1 if is_mule_m.get(node, False) else 0)
        pr = pr_vals.get(node, 0.0)
        node_size.append(6 + pr * 5000)
        node_text.append(f"{node}<br>Mule: {is_mule_m.get(node)}<br>PageRank: {pr:.5f}")

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers",
        marker=dict(
            size=node_size,
            color=node_color,
            colorscale=[[0, COLORS["accent2"]], [1, COLORS["danger"]]],
            line=dict(width=0.5, color=COLORS["bg"]),
            showscale=True,
            colorbar=dict(
                title="Mule",
                tickvals=[0, 1],
                ticktext=["Legit", "Mule"],
                thickness=12,
                len=0.5,
            ),
        ),
        text=node_text,
        hoverinfo="text",
    )

    fig_graph = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            showlegend=False,
            hovermode="closest",
            paper_bgcolor=COLORS["bg"],
            plot_bgcolor=COLORS["panel"],
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=550,
        ),
    )
    st.plotly_chart(fig_graph, use_container_width=True)

    st.info(
        f"Showing {len(list(sub_G.nodes())):,} nodes ({len(mule_nodes)} mule + "
        f"{len(sampled_legit)} legit) and {sub_G.number_of_edges():,} edges."
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════════════

with tab_dist:
    st.subheader("Feature Distributions — Mule vs Legitimate")

    feat_options = [
        "in_degree", "out_degree", "pagerank",
        "device_component_size", "weighted_in_degree",
        "total_volume", "net_flow", "account_age_days",
    ]
    sel_feat = st.selectbox("Choose feature", feat_options, index=0)

    mule_data  = df_feat.loc[df_feat["is_mule"],  sel_feat]
    legit_data = df_feat.loc[~df_feat["is_mule"], sel_feat]

    # Clip to 99th pct for readability
    clip_val = float(df_feat[sel_feat].quantile(0.99))

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=legit_data.clip(upper=clip_val),
        name="Legitimate",
        opacity=0.65,
        marker_color=COLORS["accent2"],
        histnorm="probability density",
        nbinsx=40,
    ))
    fig_dist.add_trace(go.Histogram(
        x=mule_data.clip(upper=clip_val),
        name="Mule",
        opacity=0.75,
        marker_color=COLORS["danger"],
        histnorm="probability density",
        nbinsx=40,
    ))
    fig_dist.update_layout(
        barmode="overlay",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["text"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title=sel_feat, gridcolor=COLORS["grid"]),
        yaxis=dict(title="Density",  gridcolor=COLORS["grid"]),
        title=f"Distribution of `{sel_feat}` — Mule vs Legitimate (clipped at 99th pct)",
        height=420,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Stats table
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Mule accounts**")
        st.dataframe(mule_data.describe().round(4).to_frame("value"), use_container_width=True)
    with c2:
        st.markdown("**Legitimate accounts**")
        st.dataframe(legit_data.describe().round(4).to_frame("value"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

with tab_model:
    st.subheader("Model Comparison: Account-Only vs Account+Graph")

    c1, c2 = st.columns(2)

    # PR Curves
    with c1:
        pr_a = result.pr_curve_account_only
        pr_b = result.pr_curve_account_plus_graph
        mule_rate = float(result.y_test.mean())

        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=pr_a["recall"], y=pr_a["precision"],
            mode="lines", name=f"Account-Only (AUC={result.account_only.pr_auc:.3f})",
            line=dict(color=COLORS["warn"], width=2),
        ))
        fig_pr.add_trace(go.Scatter(
            x=pr_b["recall"], y=pr_b["precision"],
            mode="lines", name=f"Account+Graph (AUC={result.account_plus_graph.pr_auc:.3f})",
            line=dict(color=COLORS["accent"], width=2),
        ))
        fig_pr.add_hline(
            y=mule_rate, line_dash="dash",
            line_color=COLORS["muted"],
            annotation_text=f"Baseline {mule_rate:.3f}",
            annotation_font_color=COLORS["muted"],
        )
        fig_pr.update_layout(
            title="Precision–Recall Curve",
            paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["panel"],
            font=dict(color=COLORS["text"]),
            legend=dict(bgcolor="rgba(0,0,0,0)", x=0.02, y=0.05),
            xaxis=dict(title="Recall",    gridcolor=COLORS["grid"], range=[0, 1]),
            yaxis=dict(title="Precision", gridcolor=COLORS["grid"], range=[0, 1.05]),
            height=380,
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # Precision@K bar
    with c2:
        k = result.account_only.k
        fig_pk = go.Figure(go.Bar(
            x=["Account-Only", "Account+Graph"],
            y=[result.account_only.precision_at_k, result.account_plus_graph.precision_at_k],
            marker_color=[COLORS["warn"], COLORS["accent"]],
            text=[
                f"{result.account_only.precision_at_k:.3f}",
                f"{result.account_plus_graph.precision_at_k:.3f}",
            ],
            textposition="outside",
            width=0.5,
        ))
        fig_pk.add_hline(
            y=mule_rate, line_dash="dash",
            line_color=COLORS["muted"],
            annotation_text=f"Random {mule_rate:.3f}",
            annotation_font_color=COLORS["muted"],
        )
        fig_pk.update_layout(
            title=f"Precision@{k}",
            paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["panel"],
            font=dict(color=COLORS["text"]),
            yaxis=dict(
                title=f"Precision@{k}",
                gridcolor=COLORS["grid"],
                range=[0, min(1.0, max(result.account_only.precision_at_k,
                                       result.account_plus_graph.precision_at_k) * 1.4)],
            ),
            height=380,
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_pk, use_container_width=True)

    # Summary table
    st.markdown("---")
    st.subheader("Full Metrics Table")
    a = result.account_only
    b = result.account_plus_graph
    full_df = pd.DataFrame({
        "Metric": [
            "PR-AUC", "ROC-AUC",
            f"Precision@{k}", f"Recall@{k}", f"Mules in Top-{k}",
        ],
        "Account-Only": [
            a.pr_auc, a.roc_auc,
            a.precision_at_k, a.recall_at_k, a.n_mules_in_top_k,
        ],
        "Account+Graph": [
            b.pr_auc, b.roc_auc,
            b.precision_at_k, b.recall_at_k, b.n_mules_in_top_k,
        ],
        "Δ (Graph − Account)": [
            b.pr_auc - a.pr_auc,
            b.roc_auc - a.roc_auc,
            b.precision_at_k - a.precision_at_k,
            b.recall_at_k - a.recall_at_k,
            b.n_mules_in_top_k - a.n_mules_in_top_k,
        ],
    })
    st.dataframe(full_df.round(4), use_container_width=True, hide_index=True)
    st.success(
        f"**PR-AUC improvement: +{result.pr_auc_lift_pct:.1f}%** "
        f"({a.pr_auc:.3f} → {b.pr_auc:.3f})  |  "
        f"**+{result.precision_at_k_lift_pp:.1f}pp Precision@100**"
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

with tab_fi:
    st.subheader("Feature Importance — Account+Graph Model")

    fi = result.feature_importance.copy()
    top_n_fi = st.slider("Show top N features", 5, len(fi), 15)
    fi_top = fi.head(top_n_fi)

    bar_colors = [
        COLORS["accent"] if g == "graph" else COLORS["accent2"]
        for g in fi_top["feature_group"]
    ]

    fig_fi = go.Figure(go.Bar(
        x=fi_top["importance"][::-1],
        y=fi_top["feature"][::-1],
        orientation="h",
        marker_color=bar_colors[::-1],
    ))
    fig_fi.update_layout(
        title=(
            f"Top-{top_n_fi} Feature Importances (GBT)<br>"
            "<sup>Teal = graph feature  |  Blue = account feature</sup>"
        ),
        paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["text"]),
        xaxis=dict(title="Importance", gridcolor=COLORS["grid"]),
        yaxis=dict(gridcolor=COLORS["grid"]),
        height=max(350, top_n_fi * 28),
        margin=dict(l=170, r=20, t=70, b=40),
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("Full Feature Importance Table")
    st.dataframe(
        fi[["feature", "feature_group", "importance"]].round(5),
        use_container_width=True,
        hide_index=True,
    )
