from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from decision_policy.risk_policy import build_risk_policy
from model_hardening.ablation import run_feature_ablation
from model_hardening.audit import export_feature_set_v1_1, run_redundancy_audit
from model_hardening.audit_doc import write_audit_document
from model_hardening.config import (
    CALIBRATION_POLICY_V1_1,
    FEATURE_SET_V1_1,
    MODEL_VERSION_V1_1,
    THRESHOLD_POLICY_V1_1,
    HardeningConfig,
)
from model_hardening.cross_validation import compare_algorithms_cv, load_train_val_frames
from model_hardening.explain_v1_1 import build_customer_examples_v1_1
from model_hardening.inference_contract import (
    build_inference_contract_v1_1,
    snapshot_baseline_model_checksums,
    validate_inference_contract,
    validate_prediction_consistency,
    verify_baseline_unchanged,
)
from model_hardening.regularization import compare_regularized_logistic
from model_hardening.threshold_ops import operational_threshold_analysis
from model_hardening.train import evaluate_calibration_v1_1, train_final_logistic_v1_1
from model_hardening.utils import sha256_file, utc_now_iso, write_json


def _write_model_card(path: Path, summary: dict) -> None:
    lines = [
        "# Model Card — Logistic Regression V1.1",
        "",
        f"**Version:** {MODEL_VERSION_V1_1}",
        f"**Feature set:** {FEATURE_SET_V1_1}",
        "",
        "## Intended use",
        "Research-hardened churn risk scoring for IBM Telco retention (not production API yet).",
        "",
        "## Data",
        "Train/val/test splits unchanged from Preprocessing V1; features migrated from FE V1 with deduplication.",
        "",
        "## Performance (validation)",
        f"- PR-AUC: {summary['metrics']['validation']['pr_auc']:.4f}",
        "",
        "## Limitations",
        "Associations not causal; capacity-constrained deployment should prefer top-percent policies.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def run_model_hardening_v1_1(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path.cwd()
    config = HardeningConfig.from_project_root(root)
    baseline_checksums = snapshot_baseline_model_checksums(config)

    redundancy = run_redundancy_audit(config)
    feature_export = export_feature_set_v1_1(config)
    feature_names = feature_export["schema"]["model_feature_names"]

    cv_results = compare_algorithms_cv(config)
    write_json(config.models_v1_1_dir / "cross_validation_results.json", cv_results)

    reg = compare_regularized_logistic(config)
    write_json(config.reports_dir / "regularization_comparison.json", reg)
    model, metrics = train_final_logistic_v1_1(config, reg["selected_hyperparameters"])

    ablation = run_feature_ablation(config, reg["selected_hyperparameters"])
    write_json(config.reports_dir / "feature_ablation_v1_1.json", ablation)

    calibration = evaluate_calibration_v1_1(config, model, feature_names)
    write_json(config.reports_dir / "calibration_analysis_v1_1.json", calibration)

    train, val, _ = load_train_val_frames(config)
    p_val = model.predict_proba(val[feature_names])[:, 1]
    y_val = val[config.target_column].astype(int).values
    threshold_report = operational_threshold_analysis(y_val, p_val, config)
    write_json(config.reports_dir / "threshold_operational_v1_1.json", threshold_report)

    top20 = next(p for p in threshold_report["capacity_policies"] if p["top_percent"] == 0.20)
    k = top20["customers_flagged"]
    order = np.argsort(-p_val)
    flagged = set(order[:k].tolist())
    effective_threshold = float(min(p_val[i] for i in flagged)) if flagged else 0.5

    risk = build_risk_policy(
        p_val,
        effective_threshold,
        "risk-policy-v1.1.0",
        MODEL_VERSION_V1_1,
        FEATURE_SET_V1_1,
    )

    out_dir = config.models_v1_1_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")

    checksums = {"model.joblib": sha256_file(out_dir / "model.joblib")}
    contract = build_inference_contract_v1_1(
        config,
        feature_names,
        calibration["selected_method"],
        THRESHOLD_POLICY_V1_1,
        "risk-policy-v1.1.0",
        checksums,
    )
    validate_inference_contract(contract)
    validate_prediction_consistency(out_dir / "model.joblib", contract, val.iloc[:5])
    write_json(out_dir / "inference_contract.json", contract)

    threshold_policy = {
        "version": THRESHOLD_POLICY_V1_1,
        "policy_type": "top_percent_capacity",
        "top_percent": 0.20,
        "effective_score_threshold": effective_threshold,
        "validation_metrics": top20,
        "operational_report": threshold_report,
        "created_at": utc_now_iso(),
    }
    write_json(out_dir / "threshold_policy.json", threshold_policy)
    write_json(out_dir / "risk_policy.json", risk)
    write_json(out_dir / "metrics.json", metrics)
    write_json(
        out_dir / "feature_set_reference.json",
        {
            "feature_set_version": FEATURE_SET_V1_1,
            "feature_dir": str(config.feature_set_v1_1_dir),
            "migration": feature_export["migration"],
        },
    )
    write_json(
        out_dir / "calibration_policy.json",
        {"version": CALIBRATION_POLICY_V1_1, **calibration},
    )
    if calibration["selected_method"] == "sigmoid":
        from decision_policy.calibration import platt_sigmoid_calibrate

        cal_dir = out_dir / "calibration"
        cal_dir.mkdir(exist_ok=True)
        platt = platt_sigmoid_calibrate(
            model.predict_proba(train[feature_names])[:, 1],
            train[config.target_column].astype(int).values,
        )
        joblib.dump(platt, cal_dir / "sigmoid_calibrator.joblib")

    examples = build_customer_examples_v1_1(config, model, val, feature_names, p_val, effective_threshold)
    write_json(
        out_dir / "explanation_metadata.json",
        {
            "version": "explainability-v1.1.0",
            "method": "coefficient_logit_reconstruction",
            "examples_dir": str(config.reports_dir / "customer_explanations_v1_1"),
            "sensitive_features_excluded": ["gender", "senior_citizen"],
        },
    )
    write_json(out_dir / "checksums.json", checksums)
    _write_model_card(out_dir / "model_card.md", {"metrics": metrics})

    write_audit_document(config, redundancy, cv_results)
    write_json(config.docs_dir / "model-hardening-v1.1-summary.json", {
        "cv": cv_results,
        "regularization": reg,
        "ablation": ablation,
        "feature_count_v1_1": len(feature_names),
    })

    verify_baseline_unchanged(config, baseline_checksums)

    return {
        "feature_names": feature_names,
        "cv_results": cv_results,
        "metrics": metrics,
        "threshold_policy": threshold_policy,
        "contract": contract,
    }


if __name__ == "__main__":
    run_model_hardening_v1_1()
