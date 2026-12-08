"""
metrics.py  –  Evaluation helpers for mule detection
=====================================================
PR-AUC and Precision@K are the primary metrics because:
  - Mule accounts are a small fraction (~5%) of the population.
  - ROC-AUC is dominated by the easy majority class (true negatives).
  - Precision@K models the realistic use-case: an analyst reviews the
    top-K alerts produced each day.

API
---
    from src.metrics import compute_metrics, precision_recall_curve_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


@dataclass
class DetectionMetrics:
    model_name: str
    pr_auc: float
    roc_auc: float
    precision_at_k: float
    recall_at_k: float
    n_mules_in_top_k: int
    k: int

    def to_dict(self) -> dict:
        return {
            "model":           self.model_name,
            "pr_auc":          round(self.pr_auc,          4),
            "roc_auc":         round(self.roc_auc,         4),
            f"precision@{self.k}": round(self.precision_at_k, 4),
            f"recall@{self.k}":    round(self.recall_at_k,    4),
            f"mules_in_top_{self.k}": self.n_mules_in_top_k,
        }


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    model_name: str = "model",
    k: int = 100,
) -> DetectionMetrics:
    """Compute PR-AUC, ROC-AUC, and Precision/Recall@K."""
    pr_auc  = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))

    top_k_idx        = np.argsort(y_score)[::-1][:k]
    n_mules_in_top_k = int(y_true[top_k_idx].sum())
    precision_at_k   = n_mules_in_top_k / k
    n_total_mules    = int(y_true.sum())
    recall_at_k      = n_mules_in_top_k / n_total_mules if n_total_mules > 0 else 0.0

    return DetectionMetrics(
        model_name=model_name,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        n_mules_in_top_k=n_mules_in_top_k,
        k=k,
    )


def precision_recall_curve_data(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> pd.DataFrame:
    """Return (precision, recall, threshold) as a tidy DataFrame."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    return pd.DataFrame({
        "precision": precision,
        "recall":    recall,
        "threshold": np.append(thresholds, np.nan),
    })
