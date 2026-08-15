from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from model_hardening.config import (
    CALIBRATION_POLICY_V1_1,
    FEATURE_SET_V1_1,
    MODEL_VERSION_V1_1,
    THRESHOLD_POLICY_V1_1,
    HardeningConfig,
)
from model_hardening.utils import read_json, sha256_file, utc_now_iso, write_json


def build_inference_contract_v1_1(
    config: HardeningConfig,
    feature_names: list[str],
    calibration_method: str,
    threshold_policy_version: str,
    risk_policy_version: str,
    checksums: dict[str, str],
) -> dict[str, Any]:
    return {
        "model_name": "logistic_regression_churn",
        "model_version": MODEL_VERSION_V1_1,
        "algorithm": "logistic",
        "feature_set_version": FEATURE_SET_V1_1,
        "preprocessing_version": "preprocessing-v1.0.0",
        "feature_pipeline_version": FEATURE_SET_V1_1,
        "ordered_feature_columns": feature_names,
        "feature_columns": feature_names,
        "feature_order_policy": "strict",
        "target_name": config.target_column,
        "positive_class": 1,
        "negative_class": 0,
        "expected_dtypes": {name: "float64" for name in feature_names},
        "required_fields": feature_names + [config.id_column],
        "optional_fields": [],
        "unknown_feature_policy": "reject",
        "missing_value_rules": "No missing values permitted in model matrix; imputation must occur upstream.",
        "default_handling": "Raise error on missing required features.",
        "calibration_method": calibration_method,
        "calibration_policy_version": CALIBRATION_POLICY_V1_1,
        "threshold_policy_version": threshold_policy_version,
        "risk_policy_version": risk_policy_version,
        "checksums": checksums,
        "created_at": utc_now_iso(),
    }


def validate_inference_contract(contract: dict[str, Any]) -> None:
    assert contract.get("positive_class") == 1
    assert contract.get("negative_class") == 0
    cols = contract.get("ordered_feature_columns") or contract.get("feature_columns")
    assert cols and len(cols) > 0
    assert contract.get("feature_order_policy") == "strict"


def predict_proba_model(model, X: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    x = X.loc[:, feature_names]
    missing = [c for c in feature_names if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    return np.clip(model.predict_proba(x)[:, 1], 0.0, 1.0)


def validate_prediction_consistency(
    model_path,
    contract: dict[str, Any],
    sample: pd.DataFrame,
    rtol: float = 1e-6,
) -> None:
    model = joblib.load(model_path)
    names = contract["ordered_feature_columns"]
    p1 = predict_proba_model(model, sample, names)
    p2 = predict_proba_model(model, sample, names)
    assert np.allclose(p1, p2, rtol=rtol)


def snapshot_baseline_model_checksums(config: HardeningConfig) -> dict[str, str]:
    d = config.models_baseline_dir
    files = [
        "model.joblib",
        "metadata.json",
        "metrics.json",
        "inference_contract.json",
        "threshold_policy.json",
    ]
    out = {}
    for f in files:
        p = d / f
        if p.exists():
            out[f] = sha256_file(p)
    return out


def verify_baseline_unchanged(config: HardeningConfig, expected: dict[str, str]) -> None:
    current = snapshot_baseline_model_checksums(config)
    for k, v in expected.items():
        if current.get(k) != v:
            raise ValueError(f"Baseline V1 artifact modified: {k}")
