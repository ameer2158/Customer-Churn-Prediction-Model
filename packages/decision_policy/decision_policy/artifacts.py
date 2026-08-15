from __future__ import annotations

from pathlib import Path

from decision_policy.config import DecisionPolicyConfig
from decision_policy.utils import read_json, sha256_file


IMMUTABLE_MODEL_FILES = (
    "model.joblib",
    "metadata.json",
    "metrics.json",
    "config_snapshot.json",
    "training_summary.json",
    "inference_contract.json",
    "checksums.json",
)


def snapshot_model_checksums(config: DecisionPolicyConfig) -> dict[str, str]:
    model_dir = config.model_dir
    checksums: dict[str, str] = {}
    for name in IMMUTABLE_MODEL_FILES:
        path = model_dir / name
        if path.exists():
            checksums[name] = sha256_file(path)
    return checksums


def verify_model_artifacts_unchanged(
    config: DecisionPolicyConfig,
    expected: dict[str, str],
) -> None:
    current = snapshot_model_checksums(config)
    for name, digest in expected.items():
        if name not in current:
            raise FileNotFoundError(f"Missing model artifact: {config.model_dir / name}")
        if current[name] != digest:
            raise ValueError(f"Model Training V1 artifact modified: {name}")


def load_validation_checksum(config: DecisionPolicyConfig) -> str:
    meta = read_json(config.features_dir / "feature_engineering_metadata.json")
    expected = meta.get("artifact_checksums", {}).get("validation_features.parquet")
    path = config.features_dir / "validation_features.parquet"
    actual = sha256_file(path)
    if expected and actual != expected:
        raise ValueError("validation_features.parquet checksum mismatch")
    return actual
