from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from model_optimization.config import TuningConfig
from model_optimization.utils import read_json, sha256_file, utc_now_iso, write_json


def _predict_top_percent(y_proba: np.ndarray, top_percent: float) -> np.ndarray:
    n = len(y_proba)
    k = max(1, int(np.ceil(n * top_percent)))
    order = np.argsort(-y_proba)
    y_pred = np.zeros(n, dtype=int)
    y_pred[order[:k]] = 1
    return y_pred


def baseline_cv_summary(config: TuningConfig) -> dict[str, float]:
    cv = read_json(config.baseline_model_dir / "cross_validation_results.json")
    summary = cv["logistic_v1_1"]["summary"]["pr_auc"]
    return {"mean_pr_auc": summary["mean"], "std_pr_auc": summary["std"]}


def evaluate_selection(
    config: TuningConfig,
    best_mean_pr_auc: float,
    best_std_pr_auc: float,
    baseline: dict[str, float],
) -> dict[str, Any]:
    gain = best_mean_pr_auc - baseline["mean_pr_auc"]
    std_ok = best_std_pr_auc <= baseline["std_pr_auc"] * 1.25
    promoted = gain >= config.min_pr_auc_improvement and std_ok
    return {
        "baseline_mean_pr_auc": baseline["mean_pr_auc"],
        "baseline_std_pr_auc": baseline["std_pr_auc"],
        "candidate_mean_pr_auc": best_mean_pr_auc,
        "candidate_std_pr_auc": best_std_pr_auc,
        "absolute_gain": gain,
        "min_required_gain": config.min_pr_auc_improvement,
        "std_acceptable": std_ok,
        "promoted": promoted,
        "decision": (
            "promote_v1_2"
            if promoted
            else "preserve_v1_1_no_meaningful_gain"
        ),
        "rationale": (
            f"CV PR-AUC gain {gain:.4f} {'meets' if gain >= config.min_pr_auc_improvement else 'below'} "
            f"threshold {config.min_pr_auc_improvement}; std {'acceptable' if std_ok else 'worse'}."
        ),
    }


def evaluate_test_once(
    config: TuningConfig,
    model,
    feature_names: list[str],
) -> dict[str, Any]:
    test = pd.read_parquet(config.features_dir / "test_features.parquet")
    X = test[feature_names]
    y = test[config.target_column].astype(int).values
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    top_pred = _predict_top_percent(proba, config.top_percent_policy)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    k = int(top_pred.sum())
    tp20 = int(((y == 1) & (top_pred == 1)).sum())
    fp20 = int(((y == 0) & (top_pred == 1)).sum())
    fn20 = int(((y == 1) & (top_pred == 0)).sum())
    return {
        "split": "test",
        "evaluated_once": True,
        "default_threshold_0_5": {
            "pr_auc": float(average_precision_score(y, proba)),
            "roc_auc": float(roc_auc_score(y, proba)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "brier_score": float(brier_score_loss(y, proba)),
            "log_loss": float(log_loss(y, proba, labels=[0, 1])),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "top_percent_policy": {
            "top_percent": config.top_percent_policy,
            "customers_flagged": k,
            "true_positives": tp20,
            "false_positives": fp20,
            "false_negatives": fn20,
            "precision": float(tp20 / (tp20 + fp20)) if (tp20 + fp20) else 0.0,
            "recall": float(tp20 / (tp20 + fn20)) if (tp20 + fn20) else 0.0,
        },
    }


def compare_to_baseline(
    config: TuningConfig,
    tuned_cv: dict[str, float],
    tuned_test: dict[str, Any],
    baseline_test_top20: dict[str, Any] | None = None,
) -> dict[str, Any]:
    baseline_metrics = read_json(config.baseline_model_dir / "metrics.json")
    baseline_cm = read_json(config.baseline_model_dir / "confusion_matrix_final.json")
    baseline_test = baseline_cm.get("test", {})
    b_top = baseline_test.get("counts", {})
    t_top = tuned_test["top_percent_policy"]

    def verdict(tuned_val: float, base_val: float, higher_better: bool = True) -> str:
        if abs(tuned_val - base_val) < 0.001:
            return "equivalent"
        if higher_better:
            return "improved" if tuned_val > base_val else "degraded"
        return "improved" if tuned_val < base_val else "degraded"

    return {
        "baseline_model": "logistic-v1.1",
        "candidate_model": "logistic-v1.2",
        "cv_mean_pr_auc": {
            "baseline": baseline_cv_summary(config)["mean_pr_auc"],
            "tuned": tuned_cv["mean_pr_auc"],
            "verdict": verdict(tuned_cv["mean_pr_auc"], baseline_cv_summary(config)["mean_pr_auc"]),
        },
        "cv_std_pr_auc": {
            "baseline": baseline_cv_summary(config)["std_pr_auc"],
            "tuned": tuned_cv["std_pr_auc"],
            "verdict": verdict(tuned_cv["std_pr_auc"], baseline_cv_summary(config)["std_pr_auc"], higher_better=False),
        },
        "test_pr_auc": {
            "baseline": baseline_test.get("metrics", {}).get("precision"),  # fix - use proper test pr auc
            "tuned": tuned_test["default_threshold_0_5"]["pr_auc"],
        },
        "top20_recall": {
            "baseline": baseline_test.get("metrics", {}).get("recall"),
            "tuned": t_top["recall"],
            "verdict": verdict(t_top["recall"], baseline_test.get("metrics", {}).get("recall", 0)),
        },
        "top20_precision": {
            "baseline": baseline_test.get("metrics", {}).get("precision"),
            "tuned": t_top["precision"],
            "verdict": verdict(t_top["precision"], baseline_test.get("metrics", {}).get("precision", 0)),
        },
    }


def snapshot_baseline_checksums(config: TuningConfig) -> dict[str, str]:
    d = config.baseline_model_dir
    files = ["model.joblib", "inference_contract.json", "metrics.json", "threshold_policy.json"]
    return {f: sha256_file(d / f) for f in files if (d / f).exists()}


def verify_baseline_unchanged(config: TuningConfig, expected: dict[str, str]) -> None:
    current = snapshot_baseline_checksums(config)
    for k, v in expected.items():
        if current.get(k) != v:
            raise ValueError(f"Baseline V1.1 artifact modified: {k}")
