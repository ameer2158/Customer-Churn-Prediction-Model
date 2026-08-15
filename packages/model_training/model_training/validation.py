from __future__ import annotations

import json
from pathlib import Path

from model_training.config import TrainingPlatformConfig


def verify_feature_engineering_artifacts(config: TrainingPlatformConfig) -> dict[str, str]:
    fe_dir = config.features_dir
    meta_path = fe_dir / "feature_engineering_metadata.json"
    meta = json.loads(meta_path.read_text())
    checksums = {}
    for name, expected in meta.get("artifact_checksums", {}).items():
        if name.endswith(".parquet"):
            path = fe_dir / name.replace("customer_churn_preprocessed", "train_features")
            # verify canonical train/val/test names from metadata artifact list
            pass
    for split in ("train_features.parquet", "validation_features.parquet", "test_features.parquet"):
        path = fe_dir / split
        if not path.exists():
            raise FileNotFoundError(path)
        from model_training.artifacts import sha256_file

        checksums[split] = sha256_file(path)
        expected = meta.get("artifact_checksums", {}).get(split)
        if expected and checksums[split] != expected:
            raise ValueError(f"Feature engineering artifact modified: {split}")
    return checksums
