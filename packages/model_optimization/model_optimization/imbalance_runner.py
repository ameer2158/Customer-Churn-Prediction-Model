from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from model_optimization.cv_runner import build_tuning_pipeline
from model_optimization.imbalance_config import (
    CLASS_WEIGHT_STRATEGIES,
    FIXED_LOGISTIC_PARAMS,
    ImbalanceConfig,
    class_weight_label,
)
from model_optimization.scorers import pr_auc_scorer
from model_optimization.selection import _predict_top_percent


def load_imbalance_data(config: ImbalanceConfig) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    train = pd.read_parquet(config.features_dir / "train_features.parquet")
    val = pd.read_parquet(config.features_dir / "validation_features.parquet")
    combined = pd.concat([train, val], ignore_index=True)
    schema = __import__("json").loads((config.features_dir / "feature_schema.json").read_text())
    feature_names = schema["model_feature_names"]
    X = combined[feature_names]
    y = combined[config.target_column].astype(int)
    return X, y, feature_names


def _oof_top_percent_metrics(y: np.ndarray, oof_proba: np.ndarray, top_percent: float) -> dict[str, float]:
    top_pred = _predict_top_percent(oof_proba, top_percent)
    tp = int(((y == 1) & (top_pred == 1)).sum())
    fp = int(((y == 0) & (top_pred == 1)).sum())
    fn = int(((y == 1) & (top_pred == 0)).sum())
    return {
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def evaluate_class_weight_strategy(
    class_weight: dict[str, Any] | str | None,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    config: ImbalanceConfig,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    params = {**FIXED_LOGISTIC_PARAMS, "clf__class_weight": class_weight}
    pipeline = build_tuning_pipeline(feature_names, config.random_state, config.max_iter)
    pipeline.set_params(**params)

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
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_estimator=False,
            error_score="raise",
        )
        converged = not any("converge" in str(w.message).lower() for w in caught)

    y_arr = y.to_numpy()
    oof_proba = np.zeros(len(y_arr), dtype=float)
    fold_rows: list[dict[str, Any]] = []
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        fold_pipe = build_tuning_pipeline(feature_names, config.random_state, config.max_iter)
        fold_pipe.set_params(**params)
        fold_pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = fold_pipe.predict_proba(X.iloc[val_idx])[:, 1]
        oof_proba[val_idx] = proba
        y_val = y_arr[val_idx]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        top = _oof_top_percent_metrics(y_val, proba, config.top_percent_policy)
        fold_rows.append(
            {
                "fold": fold_idx,
                "pr_auc": float(average_precision_score(y_val, proba)),
                "roc_auc": float(roc_auc_score(y_val, proba)),
                "precision": float(precision_score(y_val, pred, zero_division=0)),
                "recall": float(recall_score(y_val, pred, zero_division=0)),
                "f1": float(f1_score(y_val, pred, zero_division=0)),
                "brier_score": float(brier_score_loss(y_val, proba)),
                "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
                "top20_precision": top["precision"],
                "top20_recall": top["recall"],
            }
        )

    pred_oof = (oof_proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, pred_oof, labels=[0, 1]).ravel()
    top_oof = _oof_top_percent_metrics(y_arr, oof_proba, config.top_percent_policy)

    t0 = time.perf_counter()
    pipeline.fit(X, y)
    fit_time = time.perf_counter() - t0
    coef = pipeline.named_steps["clf"].coef_.ravel()

    label = class_weight_label(class_weight)
    return {
        "class_weight": class_weight,
        "class_weight_label": label,
        "mean_pr_auc": float(scores["test_pr_auc"].mean()),
        "std_pr_auc": float(scores["test_pr_auc"].std()),
        "mean_roc_auc": float(scores["test_roc_auc"].mean()),
        "mean_precision": float(scores["test_precision"].mean()),
        "mean_recall": float(scores["test_recall"].mean()),
        "mean_f1": float(scores["test_f1"].mean()),
        "oof_brier_score": float(brier_score_loss(y_arr, oof_proba)),
        "oof_confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "oof_top20_precision": top_oof["precision"],
        "oof_top20_recall": top_oof["recall"],
        "fold_pr_auc": scores["test_pr_auc"].tolist(),
        "fold_metrics": fold_rows,
        "converged": converged,
        "fit_time_seconds": fit_time,
        "nonzero_coefficients": int(np.sum(np.abs(coef) > 1e-8)),
        "pipeline_params": params,
    }


def run_imbalance_search(config: ImbalanceConfig) -> dict[str, Any]:
    X, y, feature_names = load_imbalance_data(config)
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    rows: list[dict[str, Any]] = []
    for cw in CLASS_WEIGHT_STRATEGIES:
        row = evaluate_class_weight_strategy(cw, X, y, feature_names, config, cv)
        row["gain_vs_v12_baseline"] = row["mean_pr_auc"] - __import__(
            "model_optimization.imbalance_config", fromlist=["BASELINE_CV_PR_AUC"]
        ).BASELINE_CV_PR_AUC
        rows.append(row)

    results_df = pd.DataFrame(
        [
            {
                "class_weight_label": r["class_weight_label"],
                "class_weight": str(r["class_weight"]),
                "mean_pr_auc": r["mean_pr_auc"],
                "std_pr_auc": r["std_pr_auc"],
                "mean_roc_auc": r["mean_roc_auc"],
                "mean_precision": r["mean_precision"],
                "mean_recall": r["mean_recall"],
                "mean_f1": r["mean_f1"],
                "oof_brier_score": r["oof_brier_score"],
                "oof_top20_precision": r["oof_top20_precision"],
                "oof_top20_recall": r["oof_top20_recall"],
                "gain_vs_v12_baseline": r["gain_vs_v12_baseline"],
                "converged": r["converged"],
                "nonzero_coefficients": r["nonzero_coefficients"],
            }
            for r in rows
        ]
    ).sort_values("mean_pr_auc", ascending=False)

    best = max(rows, key=lambda r: r["mean_pr_auc"])
    return {
        "rows": rows,
        "results_df": results_df,
        "best": best,
        "feature_names": feature_names,
        "X": X,
        "y": y,
    }
