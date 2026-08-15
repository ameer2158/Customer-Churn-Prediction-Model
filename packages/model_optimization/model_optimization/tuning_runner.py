from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_validate

from model_optimization.config import TuningConfig
from model_optimization.cv_runner import build_tuning_pipeline
from model_optimization.grid_builder import build_parameter_grid
from model_optimization.scorers import pr_auc_scorer


def load_tuning_data(config: TuningConfig) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    train = pd.read_parquet(config.features_dir / "train_features.parquet")
    val = pd.read_parquet(config.features_dir / "validation_features.parquet")
    combined = pd.concat([train, val], ignore_index=True)
    schema = __import__("json").loads((config.features_dir / "feature_schema.json").read_text())
    feature_names = schema["model_feature_names"]
    X = combined[feature_names]
    y = combined[config.target_column].astype(int)
    return X, y, feature_names


def _evaluate_candidate(
    params: dict[str, Any],
    candidate_id: int,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    config: TuningConfig,
    cv: StratifiedKFold,
    scoring: dict,
) -> dict[str, Any]:
    pipeline = build_tuning_pipeline(feature_names, config.random_state, config.max_iter)
    pipeline.set_params(**params)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )
    return {
        "candidate_id": candidate_id,
        **{k.replace("clf__", ""): v for k, v in params.items() if k.startswith("clf__")},
        "scale_mode": params["scale__scale_mode"],
        "mean_pr_auc": float(scores["test_pr_auc"].mean()),
        "std_pr_auc": float(scores["test_pr_auc"].std()),
        "mean_roc_auc": float(scores["test_roc_auc"].mean()),
        "mean_recall": float(scores["test_recall"].mean()),
        "mean_precision": float(scores["test_precision"].mean()),
        "mean_f1": float(scores["test_f1"].mean()),
        "mean_balanced_accuracy": float(scores["test_balanced_accuracy"].mean()),
        "mean_fit_time": float(scores["fit_time"].mean()),
        "mean_score_time": float(scores["score_time"].mean()),
        "fold_pr_auc": scores["test_pr_auc"].tolist(),
    }


def run_grid_search(config: TuningConfig) -> dict[str, Any]:
    X, y, feature_names = load_tuning_data(config)
    param_grid = build_parameter_grid()
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    scoring = {
        "pr_auc": pr_auc_scorer(),
        "roc_auc": "roc_auc",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
    }

    cache_path = config.experiment_dir / "grid_search_rows_cache.joblib"
    config.experiment_dir.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        rows = joblib.load(cache_path)
    else:
        rows = Parallel(n_jobs=min(6, config.n_jobs if config.n_jobs > 0 else 6), verbose=10)(
            delayed(_evaluate_candidate)(params, i, X, y, feature_names, config, cv, scoring)
            for i, params in enumerate(param_grid)
        )
        joblib.dump(rows, cache_path)

    results_df = pd.DataFrame(rows).sort_values("mean_pr_auc", ascending=False).reset_index(drop=True)
    results_df["rank_pr_auc"] = results_df["mean_pr_auc"].rank(ascending=False).astype(int)
    results_df["class_weight"] = results_df["class_weight"].astype(str)

    best_row = results_df.iloc[0]
    best_index = int(best_row["candidate_id"])
    best_params = param_grid[best_index]
    best_score = float(best_row["mean_pr_auc"])

    best_pipeline = build_tuning_pipeline(feature_names, config.random_state, config.max_iter)
    best_pipeline.set_params(**best_params)
    best_pipeline.fit(X, y)
    coef = best_pipeline.named_steps["clf"].coef_.ravel()
    results_df.loc[results_df["candidate_id"] == best_index, "nonzero_coefficients"] = int(
        np.sum(np.abs(coef) > 1e-8)
    )
    results_df.loc[results_df["candidate_id"] == best_index, "coefficient_l1_norm"] = float(np.abs(coef).sum())

    class SearchResult:
        best_score_ = best_score
        best_params_ = best_params
        best_index_ = best_index
        best_estimator_ = best_pipeline

    return {
        "search": SearchResult(),
        "results_df": results_df,
        "feature_names": feature_names,
        "X": X,
        "y": y,
        "best_index": best_index,
    }
