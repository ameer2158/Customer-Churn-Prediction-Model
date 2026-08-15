from __future__ import annotations

import json
from pathlib import Path

from feature_engineering_v1_3.config import FeatureEngineeringV13Config
from feature_engineering_v1_3.utils import sha256_file


V11_ARTIFACTS = (
    "train_features.parquet",
    "validation_features.parquet",
    "test_features.parquet",
    "feature_schema.json",
    "feature_engineering_metadata.json",
    "feature_migration_v1_to_v1_1.json",
)

V12_ARTIFACTS = (
    "model.joblib",
    "inference_contract.json",
    "metrics.json",
    "best_params.json",
    "cross_validation_results.json",
)


def snapshot_v11_checksums(config: FeatureEngineeringV13Config) -> dict[str, str]:
    d = config.input_features_dir
    return {f: sha256_file(d / f) for f in V11_ARTIFACTS if (d / f).exists()}


def snapshot_v12_checksums(config: FeatureEngineeringV13Config) -> dict[str, str]:
    d = config.baseline_model_dir
    return {f: sha256_file(d / f) for f in V12_ARTIFACTS if (d / f).exists()}


def verify_v11_unchanged(config: FeatureEngineeringV13Config, expected: dict[str, str]) -> None:
    current = snapshot_v11_checksums(config)
    for name, digest in expected.items():
        if current.get(name) != digest:
            raise ValueError(f"V1.1 artifact modified: {name}")


def verify_v12_unchanged(config: FeatureEngineeringV13Config, expected: dict[str, str]) -> None:
    current = snapshot_v12_checksums(config)
    for name, digest in expected.items():
        if current.get(name) != digest:
            raise ValueError(f"V1.2 model artifact modified: {name}")


def verify_v11_columns_preserved(
    config: FeatureEngineeringV13Config,
    v13_train_path: Path | None = None,
) -> None:
    import pandas as pd

    v11_schema = json.loads((config.input_features_dir / "feature_schema.json").read_text())
    path = v13_train_path or (config.output_dir / "train_features.parquet")
    v13 = pd.read_parquet(path)
    v11_train = pd.read_parquet(config.input_features_dir / "train_features.parquet")
    for col in v11_schema["model_feature_names"]:
        if not (v11_train[col].values == v13[col].values).all():
            raise ValueError(f"V1.1 column values changed in V1.3 output: {col}")
