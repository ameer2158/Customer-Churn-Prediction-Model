from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from decision_policy.artifacts import load_validation_checksum, snapshot_model_checksums, verify_model_artifacts_unchanged
from decision_policy.calibration import (
    apply_platt,
    fit_isotonic,
    platt_sigmoid_calibrate,
    select_calibration_method,
    summarize_calibration,
)
from decision_policy.config import DecisionPolicyConfig
from decision_policy.model_loader import load_selected_model, predict_proba
from decision_policy.plots_calibration import plot_calibration_comparison, plot_probability_distribution
from decision_policy.plots_threshold import plot_threshold_curves
from decision_policy.risk_policy import build_risk_policy
from decision_policy.threshold import scan_thresholds, select_threshold_candidates
from decision_policy.utils import utc_now_iso, write_json


def _write_threshold_md(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Threshold Analysis — Decision Policy V1",
        "",
        f"**Policy version:** `{payload['version']}`",
        f"**Selection method (production):** `{payload['selection_method']}`",
        f"**Selected threshold:** `{payload['selected_threshold']:.4f}`",
        "",
        "## Why objectives differ",
        "",
        "- **Max F1** balances precision and recall symmetrically; useful when false positives and false negatives are equally costly.",
        "- **Business utility** weights missed churners heavily (FN cost 5× vs FP cost 1×) and rewards true positives; typically **lowers** the threshold vs 0.5.",
        "- **Target recall (80%)** prioritizes catching churners even at the cost of more false alarms.",
        "- **Baseline 0.5** assumes default sklearn decision rule; often suboptimal for imbalanced churn.",
        "",
        "## Candidate thresholds (validation only)",
        "",
        "| Method | Threshold | Precision | Recall | F1 | Utility | Flagged |",
        "|--------|-----------|-----------|--------|----|---------|---------|",
    ]
    for key, row in payload["candidates"].items():
        lines.append(
            f"| {key} | {row['threshold']:.2f} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['business_utility']:.0f} | {row['customers_flagged']} |"
        )
    lines.append("")
    lines.append("Test set was **not** used for threshold selection.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _write_calibration_md(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Calibration Analysis — Decision Policy V1",
        "",
        f"**Policy version:** `{payload['version']}`",
        f"**Selected method:** `{payload['selected_method']}`",
        "",
        payload["decision"]["reason"],
        "",
        "| Method | Brier | Log loss | ECE | PR-AUC | ROC-AUC |",
        "|--------|-------|----------|-----|--------|---------|",
    ]
    for s in payload["methods"]:
        lines.append(
            f"| {s['method']} | {s['brier_score']:.4f} | {s['log_loss']:.4f} | "
            f"{s['expected_calibration_error']:.4f} | {s['pr_auc']:.4f} | {s['roc_auc']:.4f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def run_decision_policy_v1(
    config: DecisionPolicyConfig,
    model_checksums_before: dict[str, str] | None = None,
) -> dict[str, Any]:
    checksums_before = model_checksums_before or snapshot_model_checksums(config)
    val_checksum = load_validation_checksum(config)

    bundle = load_selected_model(config)
    fe_dir = config.features_dir
    val_df = pd.read_parquet(fe_dir / "validation_features.parquet")
    train_df = pd.read_parquet(fe_dir / "train_features.parquet")
    y_val = val_df[bundle.target_column].astype(int).values
    y_train = train_df[bundle.target_column].astype(int).values

    p_val = predict_proba(bundle, val_df)
    p_train = predict_proba(bundle, train_df)

    scan_rows = scan_thresholds(y_val, p_val, config.threshold_scan, config.business_costs)
    candidates = select_threshold_candidates(scan_rows, config.threshold_scan)
    plot_threshold_curves(scan_rows, config.plots_dir)

    selected_key = config.threshold_selection_method
    if selected_key not in candidates:
        selected_key = "business_utility"
    selected_row = candidates[selected_key]
    selected_threshold = selected_row["threshold"]

    threshold_payload = {
        "version": config.threshold_policy_version,
        "model_version": config.model_version,
        "feature_set_version": config.feature_set_version,
        "preprocessing_version": config.preprocessing_version,
        "validation_dataset_checksum": val_checksum,
        "selection_method": selected_key,
        "selected_threshold": selected_threshold,
        "validation_metrics_at_selected": selected_row,
        "business_cost_configuration": {
            "false_negative_cost": config.business_costs.false_negative_cost,
            "false_positive_cost": config.business_costs.false_positive_cost,
            "true_positive_benefit": config.business_costs.true_positive_benefit,
            "true_negative_benefit": config.business_costs.true_negative_benefit,
        },
        "candidates": candidates,
        "threshold_scan": {
            "min": config.threshold_scan.min_threshold,
            "max": config.threshold_scan.max_threshold,
            "step": config.threshold_scan.step,
        },
        "created_at": utc_now_iso(),
        "note": "Threshold selected on validation split only.",
    }
    write_json(config.reports_dir / "threshold_analysis.json", threshold_payload)
    _write_threshold_md(threshold_payload, config.reports_dir / "threshold_analysis.md")
    write_json(config.model_dir / "threshold_policy.json", threshold_payload)

    platt = platt_sigmoid_calibrate(p_train, y_train)
    iso = fit_isotonic(p_train, y_train)
    p_val_sigmoid = apply_platt(platt, p_val)
    p_val_iso = np.clip(iso.predict(p_val), 0.0, 1.0)

    cal_summaries = [
        summarize_calibration("native", y_val, p_val),
        summarize_calibration("sigmoid", y_val, p_val_sigmoid),
        summarize_calibration("isotonic", y_val, p_val_iso),
    ]
    cal_decision = select_calibration_method(
        cal_summaries,
        tolerance=config.discrimination_degradation_tolerance,
    )
    selected_cal = cal_decision["selected_method"]
    cal_dir = config.model_dir / "calibration"
    if selected_cal == "native":
        calibration_record = {
            "version": config.calibration_policy_version,
            "calibration_method": "native",
            "model_version": config.model_version,
            "feature_set_version": config.feature_set_version,
            "validation_dataset_checksum": val_checksum,
            "decision": cal_decision,
            "methods": cal_summaries,
            "created_at": utc_now_iso(),
        }
    else:
        cal_dir.mkdir(parents=True, exist_ok=True)
        if selected_cal == "sigmoid":
            joblib.dump(platt, cal_dir / "sigmoid_calibrator.joblib")
        elif selected_cal == "isotonic":
            joblib.dump(iso, cal_dir / "isotonic_calibrator.joblib")
        calibration_record = {
            "version": config.calibration_policy_version,
            "calibration_method": selected_cal,
            "model_version": config.model_version,
            "feature_set_version": config.feature_set_version,
            "validation_dataset_checksum": val_checksum,
            "decision": cal_decision,
            "methods": cal_summaries,
            "artifact_dir": str(cal_dir),
            "created_at": utc_now_iso(),
        }
    write_json(config.reports_dir / "calibration_analysis.json", calibration_record)
    _write_calibration_md(
        {
            "version": config.calibration_policy_version,
            "selected_method": selected_cal,
            "decision": cal_decision,
            "methods": cal_summaries,
        },
        config.reports_dir / "calibration_analysis.md",
    )
    plot_calibration_comparison(cal_summaries, config.plots_dir / "calibration_curve.png")
    plot_probability_distribution(p_val, y_val, config.plots_dir / "probability_distribution.png")
    write_json(config.model_dir / "calibration_policy.json", calibration_record)

    risk = build_risk_policy(
        p_val,
        selected_threshold,
        config.risk_policy_version,
        config.model_version,
        config.feature_set_version,
    )
    risk["created_at"] = utc_now_iso()
    risk["validation_dataset_checksum"] = val_checksum
    write_json(config.model_dir / "risk_policy.json", risk)

    verify_model_artifacts_unchanged(config, checksums_before)

    return {
        "threshold_policy": threshold_payload,
        "calibration_policy": calibration_record,
        "risk_policy": risk,
        "validation_proba": p_val,
        "validation_frame": val_df,
        "model_bundle": bundle,
        "model_checksums_before": checksums_before,
    }
