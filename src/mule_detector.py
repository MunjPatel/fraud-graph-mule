"""
mule_detector.py  –  Train and compare mule detectors
======================================================
Two models with identical hyperparameters are trained on a 70/30
stratified split:

  Model A — Account-Only
      Standard tabular features: account age, transfer counts, amounts,
      net flow, country, account type.

  Model B — Account+Graph
      Model A features plus graph-derived features: PageRank, in/out
      degree, weighted_in_degree, device_component_size, cluster flags.

Both use GradientBoostingClassifier (200 trees, lr=0.05, max_depth=4).
Comparison metrics: PR-AUC, ROC-AUC, Precision@K, Recall@K.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from .metrics import DetectionMetrics, compute_metrics, precision_recall_curve_data


# ── Feature sets ──────────────────────────────────────────────────────────────

ACCOUNT_ONLY_FEATURES = [
    "account_age_days",
    "initial_balance",
    "country_code",
    "acct_type_code",
    "n_sent",
    "n_received",
    "total_sent",
    "total_received",
    "avg_sent",
    "avg_received",
    "net_flow",
    "total_volume",
    "out_in_ratio",
]

GRAPH_FEATURES = [
    "out_degree",
    "in_degree",
    "pagerank",
    "weighted_in_degree",
    "device_component_size",
    "is_large_device_cluster",
    "is_fan_in",
    "is_fan_out",
    "is_high_pagerank",
]

ALL_FEATURES = ACCOUNT_ONLY_FEATURES + GRAPH_FEATURES

_GBC_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.80,
    min_samples_leaf=5,
    random_state=42,
)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class ComparisonResult:
    account_only:             DetectionMetrics
    account_plus_graph:       DetectionMetrics
    pr_curve_account_only:    pd.DataFrame
    pr_curve_account_plus_graph: pd.DataFrame
    feature_importance:       pd.DataFrame   # top features from Model B
    X_test:                   pd.DataFrame
    y_test:                   np.ndarray
    y_score_account_only:     np.ndarray
    y_score_account_plus_graph: np.ndarray

    @property
    def pr_auc_lift_pct(self) -> float:
        """Relative PR-AUC improvement of Account+Graph over Account-Only."""
        base = self.account_only.pr_auc
        return (self.account_plus_graph.pr_auc / base - 1.0) * 100.0 if base > 0 else 0.0

    @property
    def precision_at_k_lift_pp(self) -> float:
        """Absolute Precision@K gain (percentage points)."""
        return (self.account_plus_graph.precision_at_k - self.account_only.precision_at_k) * 100.0


# ── Training function ─────────────────────────────────────────────────────────

def train_and_compare(
    df: pd.DataFrame,
    test_size: float = 0.30,
    seed: int = 42,
    k: int = 100,
) -> ComparisonResult:
    """
    Train Account-Only and Account+Graph models, evaluate on held-out test set.

    Parameters
    ----------
    df        : feature DataFrame from compute_graph_features()
    test_size : fraction held out for evaluation
    seed      : random seed for train/test split
    k         : number of top-scoring accounts for Precision@K

    Returns
    -------
    ComparisonResult with metrics, PR curves, and feature importances.
    """
    df = df.copy()
    for col in ALL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    y = df["is_mule"].astype(int).values
    idx = np.arange(len(df))

    tr_idx, te_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=seed
    )

    X_acc = df[ACCOUNT_ONLY_FEATURES]
    X_all = df[ALL_FEATURES]

    # ── Model A: Account-Only ──────────────────────────────────────
    model_a = GradientBoostingClassifier(**_GBC_PARAMS)
    model_a.fit(X_acc.iloc[tr_idx], y[tr_idx])
    y_score_a = model_a.predict_proba(X_acc.iloc[te_idx])[:, 1]

    # ── Model B: Account + Graph ───────────────────────────────────
    model_b = GradientBoostingClassifier(**_GBC_PARAMS)
    model_b.fit(X_all.iloc[tr_idx], y[tr_idx])
    y_score_b = model_b.predict_proba(X_all.iloc[te_idx])[:, 1]

    y_test = y[te_idx]

    metrics_a = compute_metrics(y_test, y_score_a, model_name="Account-Only",   k=k)
    metrics_b = compute_metrics(y_test, y_score_b, model_name="Account+Graph",  k=k)

    pr_curve_a = precision_recall_curve_data(y_test, y_score_a)
    pr_curve_b = precision_recall_curve_data(y_test, y_score_b)

    fi = (
        pd.DataFrame({
            "feature":    ALL_FEATURES,
            "importance": model_b.feature_importances_,
            "feature_group": [
                "graph" if f in GRAPH_FEATURES else "account"
                for f in ALL_FEATURES
            ],
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return ComparisonResult(
        account_only=metrics_a,
        account_plus_graph=metrics_b,
        pr_curve_account_only=pr_curve_a,
        pr_curve_account_plus_graph=pr_curve_b,
        feature_importance=fi,
        X_test=X_all.iloc[te_idx].reset_index(drop=True),
        y_test=y_test,
        y_score_account_only=y_score_a,
        y_score_account_plus_graph=y_score_b,
    )
