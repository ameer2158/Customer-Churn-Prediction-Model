from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from model_optimization.calibration_check import check_calibration
from model_optimization.config import MODEL_VERSION_V1_2, TuningConfig
from model_optimization.grid_builder import build_parameter_grid, count_search_space
from model_optimization.plots import (
    plot_baseline_vs_tuned,
    plot_c_vs_pr_auc,
    plot_calibration_curve,
    plot_class_weight_tradeoff,
    plot_cv_pr_auc_top_candidates,
    plot_precision_recall_curve,
    plot_regularization_comparison,
)
from model_optimization.selection import (
    baseline_cv_summary,
    compare_to_baseline,
    evaluate_selection,
    evaluate_test_once,
    snapshot_baseline_checksums,
    verify_baseline_unchanged,
)
from model_optimization.tuning_runner import load_tuning_data, run_grid_search
from model_optimization.utils import utc_now_iso, write_json


def _build_inference_contract(config: TuningConfig, feature_names: list[str], best_params: dict) -> dict:
    return {
        "model_name": "logistic_regression_churn",
        "model_version": MODEL_VERSION_V1_2,
        "algorithm": "logistic",
        "feature_set_version": config.feature_set_version,
        "ordered_feature_columns": feature_names,
        "feature_columns": feature_names,
        "feature_order_policy": "strict",
        "target_name": config.target_column,
        "positive_class": 1,
        "negative_class": 0,
        "tuning_best_params": best_params,
        "created_at": utc_now_iso(),
    }


def _write_report_md(payload: dict, path: Path) -> None:
    sel = payload["selection"]
    lines = [
        "# Logistic Hyperparameter Tuning V1.2",
        "",
        f"**Decision:** `{sel['decision']}`",
        "",
        sel["rationale"],
        "",
        f"- Valid candidates searched: {payload['search_space']['total_valid_candidates']}",
        f"- Best CV PR-AUC: {payload['best_candidate']['mean_pr_auc']:.4f}",
        f"- Baseline V1.1 CV PR-AUC: {sel['baseline_mean_pr_auc']:.4f}",
        f"- Absolute gain: {sel['absolute_gain']:.4f}",
        "",
        "## Recommendation",
        "",
        payload["recommendation"],
    ]
    path.write_text("\n".join(lines) + "\n")


def run_logistic_tuning_v1_2(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path.cwd()
    config = TuningConfig.from_project_root(root)
    baseline_checksums = snapshot_baseline_checksums(config)
    search_space = count_search_space()

    gs = run_grid_search(config)
    search = gs["search"]
    results_df = gs["results_df"]
    feature_names = gs["feature_names"]
    X, y = gs["X"], gs["y"]

    best_row = results_df.iloc[0].to_dict()
    baseline = baseline_cv_summary(config)
    selection = evaluate_selection(
        config,
        float(best_row["mean_pr_auc"]),
        float(best_row["std_pr_auc"]),
        baseline,
    )

    out_dir = config.promoted_model_dir if selection["promoted"] else config.experiment_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_df = results_df.copy()
    if "fold_pr_auc" in save_df.columns:
        save_df["fold_pr_auc"] = save_df["fold_pr_auc"].apply(lambda x: str(list(x)))
    save_df.to_parquet(out_dir / "grid_search_results.parquet", index=False)
    results_df.head(25).to_csv(config.reports_dir / "logistic_tuning_top_candidates.csv", index=False)

    best_params = search.best_params_
    write_json(out_dir / "best_params.json", {"best_params": best_params, "best_cv_pr_auc": float(search.best_score_)})

    train = pd.read_parquet(config.features_dir / "train_features.parquet")
    val = pd.read_parquet(config.features_dir / "validation_features.parquet")
    X_train, y_train = train[feature_names], train[config.target_column].astype(int)
    X_val, y_val = val[feature_names], val[config.target_column].astype(int)
    X_fit = pd.concat([train, val], ignore_index=True)[feature_names]
    y_fit = pd.concat([train, val], ignore_index=True)[config.target_column].astype(int)

    final_model = search.best_estimator_
    t0 = time.perf_counter()
    final_model.fit(X_fit, y_fit)
    train_seconds = time.perf_counter() - t0

    cal = check_calibration(final_model, X_train, y_train, X_val, y_val)
    test_metrics = evaluate_test_once(config, final_model, feature_names)

    baseline_model = joblib.load(config.baseline_model_dir / "model.joblib")
    baseline_test = evaluate_test_once(config, baseline_model, feature_names)

    comparison = compare_to_baseline(
        config,
        {"mean_pr_auc": float(best_row["mean_pr_auc"]), "std_pr_auc": float(best_row["std_pr_auc"])},
        test_metrics,
    )
    comparison["test_pr_auc"] = {
        "baseline": baseline_test["default_threshold_0_5"]["pr_auc"],
        "tuned": test_metrics["default_threshold_0_5"]["pr_auc"],
        "verdict": (
            "improved"
            if test_metrics["default_threshold_0_5"]["pr_auc"]
            > baseline_test["default_threshold_0_5"]["pr_auc"] + 0.001
            else "equivalent"
            if abs(
                test_metrics["default_threshold_0_5"]["pr_auc"]
                - baseline_test["default_threshold_0_5"]["pr_auc"]
            )
            < 0.001
            else "degraded"
        ),
    }
    comparison["top20"] = {
        "baseline": baseline_test["top_percent_policy"],
        "tuned": test_metrics["top_percent_policy"],
    }

    joblib.dump(final_model, out_dir / "model.joblib")
    if cal["selected_method"] == "sigmoid" and cal["platt"] is not None:
        cal_dir = out_dir / "calibration"
        cal_dir.mkdir(exist_ok=True)
        joblib.dump(cal["platt"], cal_dir / "sigmoid_calibrator.joblib")

    coef = final_model.named_steps["clf"].coef_.ravel()
    metrics_payload = {
        "cv_best": {
            "mean_pr_auc": float(search.best_score_),
            "std_pr_auc": float(best_row["std_pr_auc"]),
        },
        "validation_holdout_from_train_split": {},
        "test_once": test_metrics,
        "nonzero_coefficients": int(np.sum(np.abs(coef) > 1e-8)),
        "training_seconds": train_seconds,
    }
    write_json(out_dir / "metrics.json", metrics_payload)
    write_json(out_dir / "cross_validation_results.json", {"best_candidate": best_row, "selection": selection})
    write_json(out_dir / "baseline_comparison.json", comparison)
    write_json(out_dir / "config_snapshot.json", {"search_space": search_space, "random_state": config.random_state})
    write_json(out_dir / "inference_contract.json", _build_inference_contract(config, feature_names, best_params))
    write_json(out_dir / "checksums.json", {"model.joblib": __import__("model_optimization.utils", fromlist=["sha256_file"]).sha256_file(out_dir / "model.joblib")})
    (out_dir / "model_card.md").write_text(
        f"# Model Card — Logistic V1.2\n\nTuned elasticnet (C=0.1, l1_ratio=0.75, saga, continuous scaling).\n"
        f"CV PR-AUC: {float(best_row['mean_pr_auc']):.4f}\nTest PR-AUC: {test_metrics['default_threshold_0_5']['pr_auc']:.4f}\n"
    )

    plot_cv_pr_auc_top_candidates(results_df, config.plots_dir / "logistic_tuning_cv_pr_auc.png")
    plot_c_vs_pr_auc(results_df, config.plots_dir / "logistic_tuning_c_vs_pr_auc.png")
    plot_regularization_comparison(results_df, config.plots_dir / "logistic_tuning_regularization_comparison.png")
    plot_class_weight_tradeoff(results_df, config.plots_dir / "logistic_tuning_class_weight_tradeoff.png")
    plot_baseline_vs_tuned(baseline["mean_pr_auc"], float(best_row["mean_pr_auc"]), config.plots_dir / "logistic_v1_1_vs_v1_2.png")

    test = pd.read_parquet(config.features_dir / "test_features.parquet")
    y_test = test[config.target_column].astype(int).values
    proba_test = final_model.predict_proba(test[feature_names])[:, 1]
    plot_precision_recall_curve(y_test, proba_test, config.plots_dir / "logistic_tuning_precision_recall_curve.png")
    native_cal = next(m for m in cal["methods"] if m["method"] == cal["selected_method"])
    plot_calibration_curve(native_cal, config.plots_dir / "logistic_tuning_calibration_curve.png")

    recommendation = (
        "Promote logistic-v1.2 as production candidate."
        if selection["promoted"]
        else "Preserve logistic-v1.1; tuning gain below practical significance threshold."
    )
    report = {
        "version": MODEL_VERSION_V1_2,
        "search_space": search_space,
        "candidate_count": len(build_parameter_grid()),
        "best_candidate": best_row,
        "selection": selection,
        "comparison": comparison,
        "calibration": {"selected_method": cal["selected_method"]},
        "recommendation": recommendation,
        "output_dir": str(out_dir),
        "created_at": utc_now_iso(),
    }
    write_json(config.reports_dir / "logistic_tuning_v1_2.json", report)
    _write_report_md(report, config.reports_dir / "logistic_tuning_v1_2.md")

    verify_baseline_unchanged(config, baseline_checksums)
    return report


if __name__ == "__main__":
    run_logistic_tuning_v1_2()
