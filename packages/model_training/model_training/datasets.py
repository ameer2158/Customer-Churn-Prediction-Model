from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from model_training.config import TrainingPlatformConfig


@dataclass(frozen=True)
class TrainingDatasetBundle:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    feature_names: list[str]
    target_column: str
    feature_engineering_metadata: dict
    feature_schema: dict
    preprocessing_metadata: dict


def load_training_datasets(config: TrainingPlatformConfig) -> TrainingDatasetBundle:
    fe_dir = config.features_dir
    required = [
        "train_features.parquet",
        "validation_features.parquet",
        "test_features.parquet",
        "feature_engineering_metadata.json",
        "feature_schema.json",
    ]
    for name in required:
        if not (fe_dir / name).exists():
            raise FileNotFoundError(f"Missing feature artifact: {fe_dir / name}")

    fe_meta = json.loads((fe_dir / "feature_engineering_metadata.json").read_text())
    fe_schema = json.loads((fe_dir / "feature_schema.json").read_text())
    prep_meta = json.loads(config.preprocessing_metadata_path.read_text())

    train = pd.read_parquet(fe_dir / "train_features.parquet")
    validation = pd.read_parquet(fe_dir / "validation_features.parquet")
    test = pd.read_parquet(fe_dir / "test_features.parquet")
    feature_names = fe_schema["model_feature_names"]

    return TrainingDatasetBundle(
        train=train,
        validation=validation,
        test=test,
        feature_names=feature_names,
        target_column=config.target_column,
        feature_engineering_metadata=fe_meta,
        feature_schema=fe_schema,
        preprocessing_metadata=prep_meta,
    )


def split_xy(frame: pd.DataFrame, feature_names: list[str], target_column: str):
    x = frame.loc[:, feature_names]
    y = frame[target_column].astype(int)
    return x, y
