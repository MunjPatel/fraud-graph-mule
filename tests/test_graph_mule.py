"""
test_graph_mule.py  –  Unit tests for fraud graph mule detection
================================================================
Run:
    pytest tests/test_graph_mule.py -v
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import networkx as nx
import pytest

from src.graph_builder  import GraphConfig, generate_transfer_graph
from src.graph_features import compute_graph_features
from src.mule_detector  import (
    train_and_compare,
    ACCOUNT_ONLY_FEATURES,
    GRAPH_FEATURES,
    ALL_FEATURES,
)
from src.metrics import compute_metrics, DetectionMetrics, precision_recall_curve_data


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_graph():
    """Small graph (500 accounts) for fast tests."""
    cfg = GraphConfig(
        n_accounts=500,
        n_devices=400,
        n_mule_rings=5,
        ring_size_min=5,
        ring_size_max=10,
        n_legit_transfers=1_500,
        seed=7,
    )
    return generate_transfer_graph(cfg)


@pytest.fixture(scope="module")
def features_df(small_graph):
    G_transfer, G_device, accounts, transfers_df = small_graph
    return compute_graph_features(G_transfer, G_device, accounts, transfers_df)


@pytest.fixture(scope="module")
def comparison(features_df):
    return train_and_compare(features_df, test_size=0.30, seed=7, k=50)


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGraphBuilder:
    def test_returns_correct_types(self, small_graph):
        G_transfer, G_device, accounts, transfers_df = small_graph
        assert isinstance(G_transfer, nx.DiGraph)
        assert isinstance(G_device,   nx.Graph)
        assert isinstance(accounts,   pd.DataFrame)
        assert isinstance(transfers_df, pd.DataFrame)

    def test_account_count(self, small_graph):
        _, _, accounts, _ = small_graph
        assert len(accounts) == 500

    def test_mules_injected(self, small_graph):
        _, _, accounts, _ = small_graph
        n_mules = accounts["is_mule"].sum()
        # 5 rings × 5-10 members each → at least 25 mules
        assert n_mules >= 25
        # sanity: not all accounts are mules
        assert n_mules < len(accounts) * 0.30

    def test_transfer_graph_has_all_nodes(self, small_graph):
        G_transfer, _, accounts, _ = small_graph
        assert G_transfer.number_of_nodes() == len(accounts)

    def test_transfer_graph_has_edges(self, small_graph):
        G_transfer, _, _, transfers_df = small_graph
        assert G_transfer.number_of_edges() > 0
        # Edges ≤ unique (src, dst) pairs
        assert G_transfer.number_of_edges() <= len(transfers_df)

    def test_device_graph_has_all_nodes(self, small_graph):
        _, G_device, accounts, _ = small_graph
        assert G_device.number_of_nodes() == len(accounts)

    def test_mule_ring_device_sharing(self, small_graph):
        """All accounts sharing a mule device must be in the same CC."""
        _, G_device, accounts, _ = small_graph
        mule_ids = set(accounts[accounts["is_mule"]]["account_id"])
        components = list(nx.connected_components(G_device))
        # Find the largest mule component
        largest_mule_comp_size = max(
            (len(c & mule_ids) for c in components if c & mule_ids),
            default=0,
        )
        # Each ring group shares a device → they form a component together
        assert largest_mule_comp_size >= 5

    def test_transfers_df_columns(self, small_graph):
        _, _, _, transfers_df = small_graph
        required = {"src", "dst", "amount", "is_mule_edge"}
        assert required.issubset(set(transfers_df.columns))

    def test_amounts_positive(self, small_graph):
        _, _, _, transfers_df = small_graph
        assert (transfers_df["amount"] > 0).all()

    def test_reproducibility(self):
        cfg = GraphConfig(n_accounts=100, seed=99)
        _, _, a1, _ = generate_transfer_graph(cfg)
        _, _, a2, _ = generate_transfer_graph(cfg)
        pd.testing.assert_frame_equal(a1.reset_index(drop=True), a2.reset_index(drop=True))


# ─────────────────────────────────────────────────────────────────────────────
# Graph feature tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGraphFeatures:
    def test_all_feature_columns_present(self, features_df):
        required = ALL_FEATURES + ["account_id", "is_mule"]
        for col in required:
            assert col in features_df.columns, f"Missing column: {col}"

    def test_no_all_nan_columns(self, features_df):
        for col in ALL_FEATURES:
            assert not features_df[col].isna().all(), f"All-NaN column: {col}"

    def test_pagerank_sums_to_one(self, small_graph, features_df):
        # nx pagerank sums to 1 for each strongly connected component
        # For the full graph we just check it's bounded
        pr = features_df["pagerank"]
        assert (pr >= 0).all()
        assert float(pr.sum()) == pytest.approx(1.0, abs=0.01)

    def test_degree_non_negative(self, features_df):
        assert (features_df["in_degree"]  >= 0).all()
        assert (features_df["out_degree"] >= 0).all()

    def test_device_component_size_at_least_one(self, features_df):
        assert (features_df["device_component_size"] >= 1).all()

    def test_mule_device_community_larger(self, features_df):
        """
        Mule accounts should on average belong to larger device components.
        Note: in the small fixture (500 accs / 400 devices) there is heavy
        coincidental sharing among legit accounts, so we use a modest 1.1x
        threshold rather than 2x.  On full-scale data (2000 accs / 1500 devices)
        the ratio is typically >2x.
        """
        mule_comp  = features_df.loc[features_df["is_mule"],  "device_component_size"].mean()
        legit_comp = features_df.loc[~features_df["is_mule"], "device_component_size"].mean()
        assert mule_comp > legit_comp * 1.1, (
            f"Mule component size ({mule_comp:.2f}) should be > 1.1× "
            f"legit component size ({legit_comp:.2f})"
        )

    def test_mule_pagerank_higher(self, features_df):
        """Mule accounts should have higher PageRank (they receive many transfers)."""
        mule_pr  = features_df.loc[features_df["is_mule"],  "pagerank"].mean()
        legit_pr = features_df.loc[~features_df["is_mule"], "pagerank"].mean()
        assert mule_pr > legit_pr

    def test_binary_flags_are_binary(self, features_df):
        for col in ["is_fan_in", "is_fan_out", "is_high_pagerank", "is_large_device_cluster"]:
            assert set(features_df[col].unique()).issubset({0, 1}), f"{col} not binary"

    def test_row_count_preserved(self, small_graph, features_df):
        _, _, accounts, _ = small_graph
        assert len(features_df) == len(accounts)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_perfect_classifier(self):
        y_true  = np.array([0, 0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
        m = compute_metrics(y_true, y_score, model_name="perfect", k=2)
        assert m.pr_auc   == pytest.approx(1.0, abs=1e-6)
        assert m.roc_auc  == pytest.approx(1.0, abs=1e-6)
        assert m.n_mules_in_top_k == 2
        assert m.precision_at_k   == 1.0
        assert m.recall_at_k      == 1.0

    def test_random_classifier_pr_auc_near_base_rate(self):
        rng = np.random.default_rng(42)
        y_true  = rng.choice([0, 1], size=1_000, p=[0.90, 0.10])
        y_score = rng.uniform(0, 1, size=1_000)
        m = compute_metrics(y_true, y_score, k=50)
        # Random PR-AUC should be near base rate (0.10) ± tolerance
        assert 0.03 < m.pr_auc < 0.30

    def test_metrics_dataclass_to_dict(self):
        m = DetectionMetrics(
            model_name="test", pr_auc=0.75, roc_auc=0.85,
            precision_at_k=0.60, recall_at_k=0.40,
            n_mules_in_top_k=60, k=100,
        )
        d = m.to_dict()
        assert d["model"]          == "test"
        assert d["pr_auc"]         == 0.75
        assert d["precision@100"]  == 0.60
        assert d["recall@100"]     == 0.40

    def test_pr_curve_data_shape(self):
        y_true  = np.array([0, 1, 0, 1, 1])
        y_score = np.array([0.2, 0.8, 0.3, 0.7, 0.9])
        df = precision_recall_curve_data(y_true, y_score)
        assert "precision"  in df.columns
        assert "recall"     in df.columns
        assert "threshold"  in df.columns
        assert len(df) > 0

    def test_k_larger_than_positives(self):
        """k larger than total positives should not raise."""
        y_true  = np.array([0, 0, 1])
        y_score = np.array([0.1, 0.2, 0.9])
        m = compute_metrics(y_true, y_score, k=10)
        # top-10 from 3 items → all 3 included
        assert m.n_mules_in_top_k == 1


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end model comparison tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMuleDetector:
    def test_comparison_result_has_both_models(self, comparison):
        assert comparison.account_only       is not None
        assert comparison.account_plus_graph is not None

    def test_pr_auc_above_random(self, comparison):
        mule_rate = comparison.y_test.mean()
        # Both models should beat the random baseline
        assert comparison.account_only.pr_auc       > mule_rate
        assert comparison.account_plus_graph.pr_auc > mule_rate

    def test_graph_model_beats_account_only(self, comparison):
        """
        Account+Graph should achieve higher PR-AUC than Account-Only
        because device_component_size perfectly identifies ring members.
        """
        assert comparison.account_plus_graph.pr_auc >= comparison.account_only.pr_auc

    def test_pr_auc_in_range(self, comparison):
        for m in [comparison.account_only, comparison.account_plus_graph]:
            assert 0.0 < m.pr_auc <= 1.0, f"PR-AUC out of range: {m.pr_auc}"

    def test_scores_sum_to_test_size(self, comparison):
        assert len(comparison.y_score_account_only)     == len(comparison.y_test)
        assert len(comparison.y_score_account_plus_graph) == len(comparison.y_test)

    def test_scores_in_01(self, comparison):
        for scores in [
            comparison.y_score_account_only,
            comparison.y_score_account_plus_graph,
        ]:
            assert (scores >= 0).all() and (scores <= 1).all()

    def test_feature_importance_sums_to_one(self, comparison):
        total_imp = comparison.feature_importance["importance"].sum()
        assert total_imp == pytest.approx(1.0, abs=0.001)

    def test_feature_importance_all_features_present(self, comparison):
        fi_features = set(comparison.feature_importance["feature"])
        for feat in ALL_FEATURES:
            assert feat in fi_features, f"Missing feature in importances: {feat}"

    def test_pr_curves_valid_shape(self, comparison):
        for pr in [
            comparison.pr_curve_account_only,
            comparison.pr_curve_account_plus_graph,
        ]:
            assert "precision" in pr.columns
            assert "recall"    in pr.columns
            # Precision and recall should be in [0, 1]
            assert (pr["precision"].dropna() >= 0).all()
            assert (pr["recall"].dropna()    >= 0).all()

    def test_lift_property(self, comparison):
        """ComparisonResult.pr_auc_lift_pct should be non-negative."""
        assert comparison.pr_auc_lift_pct >= 0
