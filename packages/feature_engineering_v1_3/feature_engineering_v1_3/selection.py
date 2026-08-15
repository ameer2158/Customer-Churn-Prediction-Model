from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from feature_engineering_v1_3.config import (
    ALL_V13_FEATURES,
    BASELINE_CV_PR_AUC,
    CORRELATION_PRUNE_THRESHOLD,
    FEATURE_FAMILIES,
    MIN_CV_PR_AUC_GAIN,
    FeatureEngineeringV13Config,
)
from feature_engineering_v1_3.experiments import _evaluate_family_cv, load_train_val_frames
from feature_engineering_v1_3.transformer import ChurnFeatureTransformerV13
from feature_engineering_v1_3.utils import write_json
from sklearn.model_selection import StratifiedKFold

SELECTION_CSV_COLUMNS = [
    "selection_level",
    "name",
    "mean_pr_auc",
    "gain_vs_baseline",
    "accepted",
    "threshold",
    "reason",
]


def build_selection_report_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for decision in payload.get("family_decisions", []):
        rows.append(
            {
                "selection_level": "family",
                "name": decision["family"],
                "mean_pr_auc": decision.get("mean_pr_auc"),
                "gain_vs_baseline": decision.get("gain_vs_baseline"),
                "accepted": decision.get("accepted"),
                "threshold": decision.get("threshold"),
                "reason": None,
            }
        )
    for decision in payload.get("per_feature_decisions", []):
        rows.append(
            {
                "selection_level": "feature",
                "name": decision["feature"],
                "mean_pr_auc": decision.get("mean_pr_auc_with_feature"),
                "gain_vs_baseline": decision.get("gain_vs_baseline"),
                "accepted": decision.get("accepted"),
                "threshold": payload.get("min_required_gain"),
                "reason": None,
            }
        )
    for rejected in payload.get("rejected_features", []):
        if not isinstance(rejected, dict) or "feature" not in rejected:
            continue
        rows.append(
            {
                "selection_level": "feature",
                "name": rejected["feature"],
                "mean_pr_auc": None,
                "gain_vs_baseline": rejected.get("gain_vs_baseline"),
                "accepted": False,
                "threshold": payload.get("min_required_gain"),
                "reason": rejected.get("reason"),
            }
        )
    return rows


def write_selection_report_csv(payload: dict[str, Any], path: Path) -> None:
    rows = build_selection_report_rows(payload)
    frame = pd.DataFrame(rows, columns=SELECTION_CSV_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def correlation_prune(
    frame: pd.DataFrame,
    candidate_features: list[str],
    v11_features: list[str],
    threshold: float = CORRELATION_PRUNE_THRESHOLD,
) -> tuple[list[str], list[dict[str, Any]]]:
    numeric = frame[v11_features + candidate_features].select_dtypes(include=[np.number])
    corr = numeric.corr().abs()
    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []

    for feat in candidate_features:
        if feat not in numeric.columns:
            rejected.append({"feature": feat, "reason": "missing"})
            continue
        redundant_with = None
        for existing in v11_features + accepted:
            if existing in corr.columns and feat in corr.index:
                val = corr.loc[feat, existing]
                if pd.notna(val) and val >= threshold:
                    redundant_with = existing
                    break
        if redundant_with:
            rejected.append(
                {
                    "feature": feat,
                    "reason": "high_correlation",
                    "correlated_with": redundant_with,
                    "abs_correlation": float(corr.loc[feat, redundant_with]),
                }
            )
        else:
            accepted.append(feat)
    return accepted, rejected


def select_features_by_family_gain(
    config: FeatureEngineeringV13Config,
    ablation: dict[str, Any],
) -> dict[str, Any]:
    train, val = load_train_val_frames(config)
    combined_raw = pd.concat([train, val], ignore_index=True)
    transformer = ChurnFeatureTransformerV13(config).fit(train)
    combined = transformer.transform(combined_raw)
    v11_names = transformer.v11_feature_names
    y = combined[config.target_column].astype(int)
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )

    accepted_families: list[str] = []
    family_decisions: list[dict[str, Any]] = []
    for family, feats in FEATURE_FAMILIES.items():
        if family == "baseline_v11" or not feats:
            continue
        fam_metrics = ablation["families"].get(family, {})
        gain = float(fam_metrics.get("gain_vs_baseline", -999))
        accepted = gain >= MIN_CV_PR_AUC_GAIN
        family_decisions.append(
            {
                "family": family,
                "mean_pr_auc": fam_metrics.get("mean_pr_auc"),
                "gain_vs_baseline": gain,
                "accepted": accepted,
                "threshold": MIN_CV_PR_AUC_GAIN,
            }
        )
        if accepted:
            accepted_families.append(family)

    candidate_features: list[str] = []
    for family in accepted_families:
        candidate_features.extend(FEATURE_FAMILIES[family])
    candidate_features = list(dict.fromkeys(candidate_features))

    pruned, rejected_corr = correlation_prune(combined, candidate_features, v11_names)
    feature_names = v11_names + pruned
    selected_metrics = _evaluate_family_cv(combined, y, feature_names, config, cv)

    per_feature: list[dict[str, Any]] = []
    final_accepted: list[str] = []
    final_rejected: list[dict[str, Any]] = list(rejected_corr)

    baseline_metrics = ablation["families"]["baseline_v11"]
    for feat in pruned:
        trial_names = v11_names + final_accepted + [feat]
        trial_metrics = _evaluate_family_cv(combined, y, trial_names, config, cv)
        gain = trial_metrics["mean_pr_auc"] - baseline_metrics["mean_pr_auc"]
        if gain >= MIN_CV_PR_AUC_GAIN or (
            trial_metrics["mean_pr_auc"] >= selected_metrics["mean_pr_auc"] - 0.0005
        ):
            final_accepted.append(feat)
            per_feature.append(
                {
                    "feature": feat,
                    "accepted": True,
                    "mean_pr_auc_with_feature": trial_metrics["mean_pr_auc"],
                    "gain_vs_baseline": gain,
                }
            )
        else:
            final_rejected.append(
                {
                    "feature": feat,
                    "reason": "insufficient_cv_gain",
                    "gain_vs_baseline": gain,
                }
            )

    final_names = v11_names + final_accepted
    final_metrics = _evaluate_family_cv(combined, y, final_names, config, cv)
    promoted = final_metrics["mean_pr_auc"] >= BASELINE_CV_PR_AUC + MIN_CV_PR_AUC_GAIN

    payload = {
        "baseline_cv_pr_auc": BASELINE_CV_PR_AUC,
        "min_required_gain": MIN_CV_PR_AUC_GAIN,
        "family_decisions": family_decisions,
        "accepted_families": accepted_families,
        "correlation_rejected": rejected_corr,
        "accepted_features": final_accepted,
        "rejected_features": final_rejected,
        "per_feature_decisions": per_feature,
        "final_model_features": final_names,
        "final_cv_metrics": final_metrics,
        "promoted": promoted,
        "all_candidates": ALL_V13_FEATURES,
    }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.output_dir / "feature_selection_results.json", payload)
    write_selection_report_csv(payload, config.reports_dir / "feature_selection_v1_3.csv")
    return payload
