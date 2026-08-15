from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from feature_engineering_v1_3.config import (
    FIXED_LOGISTIC_PARAMS,
    MODEL_VERSION_V1_3,
    FeatureEngineeringV13Config,
)
from feature_engineering_v1_3.experiments import build_v13_pipeline
from feature_engineering_v1_3.transformer import ChurnFeatureTransformerV13
from feature_engineering_v1_3.utils import sha256_file, utc_now_iso, write_json


def _predict_top_percent(y_proba: np.ndarray, top_percent: float) -> np.ndarray:
    n = len(y_proba)
    k = max(1, int(np.ceil(n * top_percent)))
    order = np.argsort(-y_proba)
    y_pred = np.zeros(n, dtype=int)
    y_pred[order[:k]] = 1
    return y_pred


def train_final_v13_model(
    config: FeatureEngineeringV13Config,
    selected_v13_features: list[str],
    promoted: bool,
) -> dict[str, Any]:
    out_dir = config.promoted_model_dir if promoted else config.experiment_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(config.input_features_dir / "train_features.parquet")
    val = pd.read_parquet(config.input_features_dir / "validation_features.parquet")
    test = pd.read_parquet(config.input_features_dir / "test_features.parquet")

    fit_frame = pd.concat([train, val], ignore_index=True)
    transformer = ChurnFeatureTransformerV13(config).fit(train)
    transformer.set_selected_features(selected_v13_features)

    train_out = transformer.transform(train)
    val_out = transformer.transform(val)
    test_out = transformer.transform(test)

    for name, frame in [
        ("train_features.parquet", train_out),
        ("validation_features.parquet", val_out),
        ("test_features.parquet", test_out),
    ]:
        frame.to_parquet(config.output_dir / name, index=False)

    joblib.dump(transformer, config.output_dir / "feature_pipeline.joblib")

    feature_names = transformer.get_model_feature_names()
    X_fit = pd.concat([train_out, val_out], ignore_index=True)[feature_names]
    y_fit = pd.concat([train_out, val_out], ignore_index=True)[config.target_column].astype(int)

    pipeline = build_v13_pipeline(feature_names, config)
    pipeline.set_params(**FIXED_LOGISTIC_PARAMS)
    t0 = time.perf_counter()
    pipeline.fit(X_fit, y_fit)
    train_seconds = time.perf_counter() - t0

    X_test = test_out[feature_names]
    y_test = test_out[config.target_column].astype(int).values
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    top_pred = _predict_top_percent(proba, config.top_percent_policy)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    tp20 = int(((y_test == 1) & (top_pred == 1)).sum())
    fp20 = int(((y_test == 0) & (top_pred == 1)).sum())
    fn20 = int(((y_test == 1) & (top_pred == 0)).sum())

    test_metrics = {
        "split": "test",
        "evaluated_once": True,
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_test, proba)),
        "log_loss": float(log_loss(y_test, proba, labels=[0, 1])),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "top_percent_policy": {
            "top_percent": config.top_percent_policy,
            "precision": float(tp20 / (tp20 + fp20)) if (tp20 + fp20) else 0.0,
            "recall": float(tp20 / (tp20 + fn20)) if (tp20 + fn20) else 0.0,
            "true_positives": tp20,
            "false_positives": fp20,
            "false_negatives": fn20,
        },
    }

    coef = pipeline.named_steps["clf"].coef_.ravel()
    joblib.dump(pipeline, out_dir / "model.joblib")
    joblib.dump(transformer, out_dir / "feature_pipeline.joblib")

    from feature_engineering_v1_3.config import ALL_V13_FEATURES

    schema = {
        "feature_set_version": config.feature_set_version,
        "model_feature_count": len(feature_names),
        "model_feature_names": feature_names,
        "v11_feature_count": len(transformer.v11_feature_names),
        "v13_candidate_feature_count": len(ALL_V13_FEATURES),
        "v13_selected_feature_count": len(selected_v13_features),
        "selected_v13_features": selected_v13_features,
        "v13_candidate_feature_names": list(ALL_V13_FEATURES),
        "lineage": "Derived from churn-features-v1.1.0 with additive V1.3 candidates; model uses selected subset.",
    }
    write_json(config.output_dir / "feature_schema.json", schema)

    inference_contract = {
        "model_name": "logistic_regression_churn",
        "model_version": MODEL_VERSION_V1_3,
        "algorithm": "logistic",
        "feature_set_version": config.feature_set_version,
        "ordered_feature_columns": feature_names,
        "feature_columns": feature_names,
        "feature_order_policy": "strict",
        "target_name": config.target_column,
        "positive_class": 1,
        "negative_class": 0,
        "fixed_hyperparameters": FIXED_LOGISTIC_PARAMS,
        "created_at": utc_now_iso(),
    }

    metrics_payload = {
        "test_once": test_metrics,
        "nonzero_coefficients": int(np.sum(np.abs(coef) > 1e-8)),
        "training_seconds": train_seconds,
        "feature_count": len(feature_names),
    }

    write_json(out_dir / "inference_contract.json", inference_contract)
    write_json(out_dir / "metrics.json", metrics_payload)
    write_json(out_dir / "feature_set_reference.json", schema)
    write_json(out_dir / "config_snapshot.json", {"fixed_hyperparameters": FIXED_LOGISTIC_PARAMS})
    write_json(
        out_dir / "cross_validation_results.json",
        {"note": "See feature_selection_results.json final_cv_metrics for CV on train+val"},
    )
    write_json(
        out_dir / "checksums.json",
        {"model.joblib": sha256_file(out_dir / "model.joblib")},
    )
    (out_dir / "model_card.md").write_text(
        f"# Model Card — Logistic V1.3\n\nFixed V1.2 hyperparameters on selected V1.3 features.\n"
        f"Test PR-AUC: {test_metrics['pr_auc']:.4f}\nPromoted: {promoted}\n"
    )

    return {
        "output_dir": out_dir,
        "promoted": promoted,
        "test_metrics": test_metrics,
        "feature_names": feature_names,
        "transformer": transformer,
        "model": pipeline,
    }
