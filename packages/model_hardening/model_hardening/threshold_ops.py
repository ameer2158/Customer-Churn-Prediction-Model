from __future__ import annotations

from typing import Any

import numpy as np

from decision_policy.config import BusinessCostConfig, ThresholdScanConfig
from decision_policy.threshold import metrics_at_threshold, scan_thresholds, select_threshold_candidates
from model_hardening.config import THRESHOLD_POLICY_V1_1, HardeningConfig
from model_hardening.utils import utc_now_iso, write_json


def operational_threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    config: HardeningConfig,
) -> dict[str, Any]:
    costs = BusinessCostConfig()
    scan = ThresholdScanConfig()
    rows = scan_thresholds(y_true, y_proba, scan, costs)
    candidates = select_threshold_candidates(rows, scan)
    n = len(y_true)
    capacity_policies = []
    order = np.argsort(-y_proba)
    for pct in (0.05, 0.10, 0.20, 0.30):
        k = max(1, int(np.ceil(n * pct)))
        flagged_idx = set(order[:k].tolist())
        y_pred = np.array([1 if i in flagged_idx else 0 for i in range(n)])
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        capacity_policies.append(
            {
                "policy_type": "top_percent_capacity",
                "top_percent": pct,
                "customers_flagged": k,
                "churners_detected": tp,
                "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
                "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
                "false_positives": fp,
                "expected_interventions": k,
                "business_utility": float(3 * tp - 5 * fn - 1 * fp),
            }
        )
    utility_row = candidates["business_utility"]
    return {
        "version": THRESHOLD_POLICY_V1_1,
        "selection_method_default": "operational_review",
        "recommended_operational_policy": "top_20_percent_capacity",
        "utility_optimum_unrestricted": utility_row,
        "candidate_threshold_methods": candidates,
        "capacity_policies": capacity_policies,
        "created_at": utc_now_iso(),
        "note": "Does not overwrite threshold-policy-v1.0.0 on baseline logistic model.",
    }
