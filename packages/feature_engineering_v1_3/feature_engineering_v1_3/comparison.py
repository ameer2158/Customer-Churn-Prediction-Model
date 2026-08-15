from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from feature_engineering_v1_3.config import BASELINE_CV_PR_AUC, FeatureEngineeringV13Config
from feature_engineering_v1_3.plots import plot_metric_comparison, plot_pr_curve_comparison
from feature_engineering_v1_3.utils import sha256_file, write_json


def _load_baseline_feature_names(config: FeatureEngineeringV13Config) -> list[str]:
    ref_path = config.baseline_model_dir / "feature_set_reference.json"
    if ref_path.exists():
        payload = json.loads(ref_path.read_text())
        return list(payload["model_feature_names"])
    contract_path = config.baseline_model_dir / "inference_contract.json"
    payload = json.loads(contract_path.read_text())
    return list(payload["ordered_feature_columns"])


def _load_baseline_test_metrics(config: FeatureEngineeringV13Config) -> dict[str, Any]:
    metrics_path = config.baseline_model_dir / "metrics.json"
    payload = json.loads(metrics_path.read_text())
    default = payload["test_once"]["default_threshold_0_5"]
    top = payload["test_once"]["top_percent_policy"]
    return {
        "pr_auc": default["pr_auc"],
        "roc_auc": default["roc_auc"],
        "precision": default["precision"],
        "recall": default["recall"],
        "f1": default["f1"],
        "brier_score": default["brier_score"],
        "log_loss": default["log_loss"],
        "confusion_matrix": default["confusion_matrix"],
        "top_percent_policy": top,
        "cv_pr_auc": payload["cv_best"]["mean_pr_auc"],
        "nonzero_coefficients": payload["nonzero_coefficients"],
        "feature_count": 67,
        "model_size_bytes": (config.baseline_model_dir / "model.joblib").stat().st_size,
    }


def _classify_delta(delta: float, metric: str, higher_is_better: bool = True) -> str:
    tol = 0.002 if metric in ("pr_auc", "roc_auc", "f1") else 0.01
    if higher_is_better:
        if delta > tol:
            return "improved"
        if delta < -tol:
            return "degraded"
        return "equivalent"
    if delta < -tol:
        return "improved"
    if delta > tol:
        return "degraded"
    return "equivalent"


def compare_v12_v13(
    config: FeatureEngineeringV13Config,
    train_result: dict[str, Any],
    selection: dict[str, Any],
    promoted: bool,
) -> dict[str, Any]:
    v13_dir = train_result["output_dir"]
    v13_metrics = train_result["test_metrics"]
    v12_metrics = _load_baseline_test_metrics(config)

    model_v13 = joblib.load(v13_dir / "model.joblib")
    model_v12 = joblib.load(config.baseline_model_dir / "model.joblib")

    test_v11 = pd.read_parquet(config.input_features_dir / "test_features.parquet")
    test_v13 = pd.read_parquet(config.output_dir / "test_features.parquet")
    y_test = test_v13[config.target_column].astype(int).values

    v12_features = _load_baseline_feature_names(config)
    v13_features = train_result["feature_names"]
    proba_v12 = model_v12.predict_proba(test_v11[v12_features])[:, 1]
    proba_v13 = model_v13.predict_proba(test_v13[v13_features])[:, 1]

    deltas: dict[str, float] = {}
    verdicts: dict[str, str] = {}
    for key in ("pr_auc", "roc_auc", "precision", "recall", "f1"):
        deltas[key] = float(v13_metrics[key] - v12_metrics[key])
        verdicts[key] = _classify_delta(deltas[key], key, higher_is_better=True)
    for key in ("brier_score", "log_loss"):
        deltas[key] = float(v13_metrics[key] - v12_metrics[key])
        verdicts[key] = _classify_delta(deltas[key], key, higher_is_better=False)

    top12 = v12_metrics["top_percent_policy"]
    top13 = v13_metrics["top_percent_policy"]
    deltas["top20_precision"] = float(top13["precision"] - top12["precision"])
    deltas["top20_recall"] = float(top13["recall"] - top12["recall"])
    verdicts["top20_precision"] = _classify_delta(deltas["top20_precision"], "pr_auc")
    verdicts["top20_recall"] = _classify_delta(deltas["top20_recall"], "pr_auc")

    cv_gain = selection["final_cv_metrics"]["mean_pr_auc"] - BASELINE_CV_PR_AUC
    overall = "improved" if promoted and cv_gain >= 0.002 and verdicts["pr_auc"] != "degraded" else (
        "equivalent" if verdicts["pr_auc"] == "equivalent" and not promoted else "degraded"
    )
    if promoted and verdicts["pr_auc"] in ("improved", "equivalent"):
        overall = "improved" if cv_gain >= 0.002 else "equivalent"

    payload = {
        "baseline_model": "logistic-v1.2",
        "candidate_model": "logistic-v1.3" if promoted else "logistic-feature-engineering-v1.3",
        "promoted": promoted,
        "overall_verdict": overall,
        "cv_gain_vs_v12_baseline": cv_gain,
        "v1_2": {"test_metrics": v12_metrics},
        "v1_3": {
            "test_metrics": {
                **v13_metrics,
                "nonzero_coefficients": int(np.sum(np.abs(model_v13.named_steps["clf"].coef_) > 1e-8)),
                "feature_count": len(v13_features),
                "model_size_bytes": (v13_dir / "model.joblib").stat().st_size,
            }
        },
        "deltas": deltas,
        "metric_verdicts": verdicts,
        "feature_count_delta": len(v13_features) - len(v12_features),
        "nonzero_coefficient_delta": int(
            np.sum(np.abs(model_v13.named_steps["clf"].coef_) > 1e-8)
        )
        - v12_metrics["nonzero_coefficients"],
    }

    config.reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.reports_dir / "logistic_v1_2_vs_v1_3.json", payload)
    (config.reports_dir / "logistic_v1_2_vs_v1_3.md").write_text(_comparison_md(payload))

    plot_pr_curve_comparison(y_test, proba_v12, proba_v13, config)
    plot_metric_comparison(payload, config)

    baseline_comparison = {
        "reference_baseline": "models/logistic-v1.2",
        "comparison": payload,
        "checksums": {
            "v1_2_model": sha256_file(config.baseline_model_dir / "model.joblib"),
            "v1_3_model": sha256_file(v13_dir / "model.joblib"),
        },
    }
    write_json(v13_dir / "baseline_comparison.json", baseline_comparison)
    return payload


def _comparison_md(payload: dict[str, Any]) -> str:
    v12 = payload["v1_2"]["test_metrics"]
    v13 = payload["v1_3"]["test_metrics"]
    lines = [
        "# Logistic V1.2 vs V1.3",
        "",
        f"**Overall verdict:** {payload['overall_verdict']}",
        f"**Promoted:** {payload['promoted']}",
        "",
        "## Test metrics",
        "",
        "| Metric | V1.2 | V1.3 | Delta | Verdict |",
        "|--------|------|------|-------|---------|",
    ]
    for key in ("pr_auc", "roc_auc", "precision", "recall", "f1", "brier_score", "log_loss"):
        lines.append(
            f"| {key} | {v12[key]:.4f} | {v13[key]:.4f} | "
            f"{payload['deltas'][key]:+.4f} | {payload['metric_verdicts'][key]} |"
        )
    lines.extend(
        [
            "",
            f"- CV gain vs V1.2 baseline: **{payload['cv_gain_vs_v12_baseline']:+.4f}**",
            f"- Feature count: {v12['feature_count']} → {v13['feature_count']}",
            f"- Non-zero coefficients: {v12['nonzero_coefficients']} → {v13['nonzero_coefficients']}",
        ]
    )
    return "\n".join(lines) + "\n"
