from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from decision_policy.config import BusinessCostConfig, ThresholdScanConfig


def _rates_from_cm(tn: int, fp: int, fn: int, tp: int, n: int) -> dict[str, float]:
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    predicted_positive_rate = (tp + fp) / n if n else 0.0
    return {
        "specificity": float(specificity),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "predicted_positive_rate": float(predicted_positive_rate),
    }


def business_utility(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    costs: BusinessCostConfig,
) -> float:
    return (
        costs.true_positive_benefit * tp
        - costs.false_negative_cost * fn
        - costs.false_positive_cost * fp
        + costs.true_negative_benefit * tn
    )


def metrics_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    costs: BusinessCostConfig,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = len(y_true)
    base = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "customers_flagged": int(tp + fp),
        "churners_detected": int(tp),
        "non_churners_incorrectly_flagged": int(fp),
        "business_utility": float(business_utility(tn, fp, fn, tp, costs)),
    }
    base.update(_rates_from_cm(tn, fp, fn, tp, n))
    return base


def scan_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    scan: ThresholdScanConfig,
    costs: BusinessCostConfig,
) -> list[dict[str, Any]]:
    thresholds = np.arange(scan.min_threshold, scan.max_threshold + scan.step / 2, scan.step)
    return [metrics_at_threshold(y_true, y_proba, float(t), costs) for t in thresholds]


def select_threshold_candidates(
    rows: list[dict[str, Any]],
    scan: ThresholdScanConfig,
) -> dict[str, dict[str, Any]]:
    by_f1 = max(rows, key=lambda r: r["f1"])
    by_utility = max(rows, key=lambda r: r["business_utility"])
    baseline = min(rows, key=lambda r: abs(r["threshold"] - 0.5))
    recall_target = None
    eligible = [r for r in rows if r["recall"] >= scan.target_recall]
    if eligible:
        recall_target = min(eligible, key=lambda r: r["threshold"])
    else:
        recall_target = max(rows, key=lambda r: r["recall"])
    return {
        "max_f1": by_f1,
        "business_utility": by_utility,
        f"target_recall_{int(scan.target_recall * 100)}": recall_target,
        "baseline_0_5": baseline,
    }
