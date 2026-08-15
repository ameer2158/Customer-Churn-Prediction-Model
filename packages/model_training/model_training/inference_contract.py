from __future__ import annotations

from typing import Any


def build_inference_contract(
    feature_names: list[str],
    target_column: str,
    algorithm: str,
    model_version: str,
) -> dict[str, Any]:
    return {
        "model_version": model_version,
        "algorithm": algorithm,
        "target_column": target_column,
        "feature_names": feature_names,
        "input_schema": {name: "float" for name in feature_names},
        "output_schema": {"churn_probability": "float", "churn_pred": "int"},
        "threshold_policy": "optimize_after_training",
    }
