from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from feature_engineering_v1_3.config import (
    BASELINE_CV_PR_AUC,
    CONTINUOUS_V13_FEATURES,
    FEATURE_FAMILIES,
    FIXED_LOGISTIC_PARAMS,
    FeatureEngineeringV13Config,
)
from feature_engineering_v1_3.transformer import ChurnFeatureTransformerV13
from feature_engineering_v1_3.utils import write_json
from model_optimization.cv_runner import FeatureScaleTransformer
from model_optimization.scaling import CONTINUOUS_FEATURES
from model_optimization.scorers import pr_auc_scorer

EXPERIMENT_FAMILIES = [
    "baseline_v11",
    "lifecycle",
    "relative_price",
    "billing",
    "service",
    "interactions",
    "value_mismatch",
    "stability",
    "revenue",
    "all_approved",
]


def _continuous_feature_names(feature_names: list[str]) -> list[str]:
    continuous_set = CONTINUOUS_FEATURES | CONTINUOUS_V13_FEATURES
    return [f for f in feature_names if f in continuous_set]


def build_v13_pipeline(feature_names: list[str], config: FeatureEngineeringV13Config) -> Pipeline:
    return Pipeline(
        [
            ("scale", FeatureScaleTransformer(feature_names=feature_names)),
            (
                "clf",
                LogisticRegression(
                    max_iter=config.max_iter,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def _family_feature_names(
    v11_names: list[str],
    family: str,
    approved_v13: list[str] | None = None,
) -> list[str]:
    if family == "baseline_v11":
        return list(v11_names)
    if family == "all_approved":
        if approved_v13 is not None:
            extras = approved_v13
        else:
            extras = [
                feat
                for key, feats in FEATURE_FAMILIES.items()
                if key != "baseline_v11"
                for feat in feats
            ]
        return list(v11_names) + list(extras)
    extras = ChurnFeatureTransformerV13.family_features(family)
    return list(v11_names) + list(extras)


def load_train_val_frames(config: FeatureEngineeringV13Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(config.input_features_dir / "train_features.parquet")
    val = pd.read_parquet(config.input_features_dir / "validation_features.parquet")
    return train, val


def _evaluate_family_cv(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    config: FeatureEngineeringV13Config,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    pipeline = build_v13_pipeline(feature_names, config)
    pipeline.set_params(**FIXED_LOGISTIC_PARAMS)

    scoring = {
        "pr_auc": pr_auc_scorer(),
        "roc_auc": "roc_auc",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scores = cross_validate(
            pipeline,
            X[feature_names],
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        converged = not any("converge" in str(w.message).lower() for w in caught)

    t0 = time.perf_counter()
    pipeline.fit(X[feature_names], y)
    fit_time = time.perf_counter() - t0
    coef = pipeline.named_steps["clf"].coef_.ravel()
    proba = pipeline.predict_proba(X[feature_names])[:, 1]
    brier = float(brier_score_loss(y, proba))

    return {
        "mean_pr_auc": float(scores["test_pr_auc"].mean()),
        "std_pr_auc": float(scores["test_pr_auc"].std()),
        "mean_roc_auc": float(scores["test_roc_auc"].mean()),
        "mean_precision": float(scores["test_precision"].mean()),
        "mean_recall": float(scores["test_recall"].mean()),
        "mean_f1": float(scores["test_f1"].mean()),
        "brier_score": brier,
        "feature_count": len(feature_names),
        "nonzero_coefficients": int(np.sum(np.abs(coef) > 1e-8)),
        "converged": converged,
        "fit_time_seconds": fit_time,
        "fold_pr_auc": scores["test_pr_auc"].tolist(),
        "gain_vs_baseline": float(scores["test_pr_auc"].mean()) - BASELINE_CV_PR_AUC,
    }


def run_family_ablation(
    config: FeatureEngineeringV13Config,
    approved_v13: list[str] | None = None,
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

    results: dict[str, Any] = {}
    rows = []
    for family in EXPERIMENT_FAMILIES:
        feature_names = _family_feature_names(v11_names, family, approved_v13)
        metrics = _evaluate_family_cv(combined, y, feature_names, config, cv)
        results[family] = metrics
        rows.append({"family": family, **metrics})

    results_df = pd.DataFrame(rows)
    payload = {
        "baseline_cv_pr_auc": BASELINE_CV_PR_AUC,
        "fixed_hyperparameters": FIXED_LOGISTIC_PARAMS,
        "families": results,
        "created_at": pd.Timestamp.utcnow().isoformat(),
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.output_dir / "feature_family_ablation.json", payload)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(config.reports_dir / "feature_family_ablation_v1_3.csv", index=False)
    return payload


def evaluate_selected_feature_set(
    config: FeatureEngineeringV13Config,
    selected_v13: list[str],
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
    feature_names = v11_names + selected_v13
    return _evaluate_family_cv(combined, y, feature_names, config, cv)
