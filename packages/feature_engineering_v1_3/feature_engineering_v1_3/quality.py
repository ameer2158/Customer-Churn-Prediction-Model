from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from feature_engineering_v1_3.config import ALL_V13_FEATURES, FeatureEngineeringV13Config
from feature_engineering_v1_3.transformer import ChurnFeatureTransformerV13


def validate_feature_outputs(
    train_out: pd.DataFrame,
    val_out: pd.DataFrame,
    test_out: pd.DataFrame,
    transformer: ChurnFeatureTransformerV13,
    config: FeatureEngineeringV13Config,
) -> None:
    for name, frame in [("train", train_out), ("validation", val_out), ("test", test_out)]:
        if frame.isna().any().any():
            cols = frame.columns[frame.isna().any()].tolist()
            raise ValueError(f"NaN values found in {name} features: {cols[:10]}")
        numeric = frame.select_dtypes(include=[np.number])
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError(f"Infinite values found in {name} features")
    if list(train_out.columns) != list(val_out.columns) != list(test_out.columns):
        raise ValueError("Schema mismatch across splits")
    model_features = transformer.get_model_feature_names()
    if config.target_column in model_features:
        raise ValueError("Target leakage: churn in model features")


def build_quality_report(
    train_in: pd.DataFrame,
    train_out: pd.DataFrame,
    val_out: pd.DataFrame,
    test_out: pd.DataFrame,
    model_features: list[str],
    transformer: ChurnFeatureTransformerV13,
) -> dict[str, Any]:
    matrix = train_out[model_features]
    numeric = matrix.select_dtypes(include=[np.number])
    variances = numeric.var(numeric_only=True)
    constant = variances[variances == 0].index.tolist()
    near_constant = variances[variances < 1e-6].index.tolist()
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr_pairs = [
        {"feature_a": col, "feature_b": row, "abs_correlation": float(upper.loc[row, col])}
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= 0.95
    ]
    duplicate_cols = matrix.T.duplicated().pipe(lambda s: s[s].index.tolist())

    ratio_cols = [c for c in ALL_V13_FEATURES if "ratio" in c or c.endswith("_available")]
    ratio_violations: dict[str, dict[str, float]] = {}
    for col in ratio_cols:
        if col in train_out.columns:
            s = train_out[col]
            ratio_violations[col] = {
                "min": float(s.min()),
                "max": float(s.max()),
            }

    return {
        "input_feature_count": int(train_in.shape[1]),
        "output_feature_count": int(train_out.shape[1]),
        "v13_feature_count": len(transformer.selected_v13_features or ALL_V13_FEATURES),
        "model_feature_count": len(model_features),
        "missing_values": int(train_out.isna().sum().sum()),
        "infinite_values": int(np.isinf(numeric.to_numpy()).sum()),
        "constant_features": constant,
        "near_constant_features": near_constant,
        "duplicate_features": duplicate_cols,
        "high_correlation_pairs": high_corr_pairs[:50],
        "ratio_range_checks": ratio_violations,
        "schema_equal_across_splits": list(train_out.columns)
        == list(val_out.columns)
        == list(test_out.columns),
        "target_leakage_checks": {"churn_in_model_features": False},
        "train_fitted_parameters": {
            "high_charge_threshold": transformer.fit_state.high_charge_threshold,
            "high_price_threshold": transformer.fit_state.high_price_threshold,
            "revenue_risk_threshold": transformer.fit_state.revenue_risk_threshold,
        },
    }
