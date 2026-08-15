from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from model_hardening.config import HardeningConfig


def _metrics(y_true, y_proba, threshold=0.5) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }


def load_train_val_frames(config: HardeningConfig) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    fe = config.feature_set_v1_1_dir
    schema = __import__("json").loads((fe / "feature_schema.json").read_text())
    names = schema["model_feature_names"]
    train = pd.read_parquet(fe / "train_features.parquet")
    val = pd.read_parquet(fe / "validation_features.parquet")
    return train, val, names


def run_cross_validation_stability(
    config: HardeningConfig,
    train_fn,
    algorithm: str,
) -> dict[str, Any]:
    train, val, names = load_train_val_frames(config)
    combined = pd.concat([train, val], ignore_index=True)
    X = combined[names]
    y = combined[config.target_column].astype(int).values
    skf = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    fold_rows = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        model = train_fn()
        model.fit(X.iloc[tr_idx], y[tr_idx])
        proba = model.predict_proba(X.iloc[va_idx])[:, 1]
        m = _metrics(y[va_idx], proba)
        m["fold"] = fold
        fold_rows.append(m)
    keys = ["pr_auc", "roc_auc", "recall", "precision", "f1", "brier_score"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in fold_rows]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return {
        "algorithm": algorithm,
        "folds": fold_rows,
        "summary": summary,
        "n_folds": config.cv_folds,
        "data": "train+validation only (test excluded)",
    }


def compare_algorithms_cv(config: HardeningConfig) -> dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        from xgboost import XGBClassifier
    except ImportError:
        XGBClassifier = None

    def logistic():
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=config.random_state,
                    ),
                ),
            ]
        )

    def rf():
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=config.random_state,
            n_jobs=-1,
        )

    def xgb():
        meta = __import__("json").loads(config.preprocessing_metadata_path.read_text())
        spw = meta.get("scale_pos_weight", 1.0)
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=spw,
            random_state=config.random_state,
            eval_metric="logloss",
        )

    results = {
        "logistic_v1_1": run_cross_validation_stability(config, logistic, "logistic_v1_1"),
        "random_forest_v1_baseline": run_cross_validation_stability(config, rf, "random_forest"),
    }
    if XGBClassifier is not None:
        results["xgboost_v1_baseline"] = run_cross_validation_stability(config, xgb, "xgboost")
    return results
