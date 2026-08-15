from __future__ import annotations

from typing import Any

import joblib
import numpy as np

from model_optimization.imbalance_config import (
    BASELINE_CV_PR_AUC,
    BASELINE_CV_STD_PR_AUC,
    ImbalanceConfig,
)
from model_optimization.selection import evaluate_test_once
from model_optimization.utils import read_json, sha256_file, write_json


def _baseline_test_metrics(config: ImbalanceConfig) -> dict[str, Any]:
    payload = read_json(config.baseline_model_dir / "metrics.json")
    return payload["test_once"]


def select_best_strategy(
    config: ImbalanceConfig,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_test = _baseline_test_metrics(config)
    baseline_top20_p = baseline_test["top_percent_policy"]["precision"]
    baseline_top20_r = baseline_test["top_percent_policy"]["recall"]

    ranked = sorted(rows, key=lambda r: r["mean_pr_auc"], reverse=True)
    best = ranked[0]
    baseline_row = next(r for r in rows if r["class_weight"] is None)

    decisions: list[dict[str, Any]] = []
    for row in ranked:
        gain = row["mean_pr_auc"] - BASELINE_CV_PR_AUC
        std_ok = row["std_pr_auc"] <= BASELINE_CV_STD_PR_AUC * 1.25
        min_fold = min(row["fold_pr_auc"])
        fold_stable = min_fold >= BASELINE_CV_PR_AUC - 0.015
        top20_ok = (
            row["oof_top20_precision"] >= baseline_top20_p - 0.01
            and row["oof_top20_recall"] >= baseline_top20_r - 0.01
        )
        cv_ok = gain >= config.min_cv_pr_auc_gain and std_ok and fold_stable
        decisions.append(
            {
                "class_weight_label": row["class_weight_label"],
                "mean_pr_auc": row["mean_pr_auc"],
                "gain_vs_v12": gain,
                "std_pr_auc": row["std_pr_auc"],
                "oof_top20_precision": row["oof_top20_precision"],
                "oof_top20_recall": row["oof_top20_recall"],
                "cv_acceptable": cv_ok,
                "top20_acceptable": top20_ok,
                "promotion_eligible": cv_ok and top20_ok,
            }
        )

    promoted = False
    selected = baseline_row
    for row in ranked:
        decision = next(d for d in decisions if d["class_weight_label"] == row["class_weight_label"])
        if decision["promotion_eligible"]:
            promoted = True
            selected = row
            break

    rationale = (
        f"Selected `{selected['class_weight_label']}` with CV PR-AUC {selected['mean_pr_auc']:.4f} "
        f"(gain {selected['mean_pr_auc'] - BASELINE_CV_PR_AUC:+.4f} vs V1.2). "
    )
    if promoted:
        rationale += "Meets CV gain, fold stability, and OOF top-20% guardrails."
    else:
        rationale += (
            "No strategy met all promotion guardrails; preserving logistic-v1.2 as production candidate."
        )

    return {
        "baseline_cv_pr_auc": BASELINE_CV_PR_AUC,
        "baseline_cv_std_pr_auc": BASELINE_CV_STD_PR_AUC,
        "baseline_test_top20_precision": baseline_top20_p,
        "baseline_test_top20_recall": baseline_top20_r,
        "selected_class_weight": selected["class_weight"],
        "selected_class_weight_label": selected["class_weight_label"],
        "selected_cv_metrics": {
            "mean_pr_auc": selected["mean_pr_auc"],
            "std_pr_auc": selected["std_pr_auc"],
            "gain_vs_v12": selected["mean_pr_auc"] - BASELINE_CV_PR_AUC,
            "oof_top20_precision": selected["oof_top20_precision"],
            "oof_top20_recall": selected["oof_top20_recall"],
        },
        "best_by_pr_auc_label": best["class_weight_label"],
        "promoted": promoted,
        "decisions": decisions,
        "rationale": rationale,
    }


def train_and_evaluate_final(
    config: ImbalanceConfig,
    selected: dict[str, Any],
    feature_names: list[str],
    X,
    y,
    promoted: bool,
) -> dict[str, Any]:
    from model_optimization.cv_runner import build_tuning_pipeline

    out_dir = config.output_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_tuning_pipeline(feature_names, config.random_state, config.max_iter)
    pipeline.set_params(**selected["pipeline_params"])
    pipeline.fit(X, y)
    joblib.dump(pipeline, out_dir / "model.joblib")

    test_metrics = evaluate_test_once(
        __import__("model_optimization.config", fromlist=["TuningConfig"]).TuningConfig(
            features_dir=config.features_dir,
            baseline_model_dir=config.baseline_model_dir,
            top_percent_policy=config.top_percent_policy,
        ),
        pipeline,
        feature_names,
    )

    baseline_test = _baseline_test_metrics(config)
    comparison = {
        "baseline_model": "logistic-v1.2",
        "candidate_model": "logistic-v1.3-imbalance",
        "promoted": promoted,
        "cv_pr_auc_gain": selected["mean_pr_auc"] - BASELINE_CV_PR_AUC,
        "test_pr_auc": {
            "v1_2": baseline_test["default_threshold_0_5"]["pr_auc"],
            "v1_3_imbalance": test_metrics["default_threshold_0_5"]["pr_auc"],
        },
        "test_top20_precision": {
            "v1_2": baseline_test["top_percent_policy"]["precision"],
            "v1_3_imbalance": test_metrics["top_percent_policy"]["precision"],
        },
        "test_top20_recall": {
            "v1_2": baseline_test["top_percent_policy"]["recall"],
            "v1_3_imbalance": test_metrics["top_percent_policy"]["recall"],
        },
    }

    write_json(out_dir / "metrics.json", {"cv_selected": selected, "test_once": test_metrics, "promoted": promoted})
    write_json(out_dir / "best_params.json", {"best_params": selected["pipeline_params"], "class_weight_label": selected["class_weight_label"]})
    write_json(out_dir / "baseline_comparison.json", comparison)
    write_json(out_dir / "checksums.json", {"model.joblib": sha256_file(out_dir / "model.joblib")})

    return {"test_metrics": test_metrics, "comparison": comparison, "output_dir": out_dir}


def snapshot_v12_checksums(config: ImbalanceConfig) -> dict[str, str]:
    d = config.baseline_model_dir
    files = ["model.joblib", "best_params.json", "metrics.json", "inference_contract.json"]
    return {f: sha256_file(d / f) for f in files if (d / f).exists()}


def verify_v12_unchanged(config: ImbalanceConfig, expected: dict[str, str]) -> None:
    current = snapshot_v12_checksums(config)
    for name, digest in expected.items():
        if current.get(name) != digest:
            raise ValueError(f"logistic-v1.2 artifact modified: {name}")
