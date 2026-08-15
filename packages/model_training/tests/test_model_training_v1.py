from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_training.config import TrainingPlatformConfig
from model_training.experiment import TrainingExperimentV1
from model_training.trainers import TRAINER_REGISTRY, create_trainer
from model_training.utils import load_model_config
from model_training.validation import verify_feature_engineering_artifacts


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture
def config(project_root: Path) -> TrainingPlatformConfig:
    return TrainingPlatformConfig.from_project_root(project_root)


def test_trainer_polymorphism(config: TrainingPlatformConfig) -> None:
    assert set(TRAINER_REGISTRY.keys()) == {"dummy", "logistic", "random_forest", "xgboost"}


def test_config_loading(config: TrainingPlatformConfig) -> None:
    for name in config.model_configs:
        cfg = load_model_config(config.configs_dir / f"{name}.yaml")
        assert cfg["algorithm"] == name


def test_feature_artifacts_unchanged(config: TrainingPlatformConfig) -> None:
    verify_feature_engineering_artifacts(config)


def test_training_platform_end_to_end(config: TrainingPlatformConfig) -> None:
    result = TrainingExperimentV1(config).run()
    assert result["best_model"] in config.model_configs
    registry_path = config.models_dir / "model_registry.json"
    assert registry_path.exists()
    registry = json.loads(registry_path.read_text())
    assert len(registry["models"]) == 4
    for name in config.model_configs:
        model_dir = config.models_dir / name
        assert (model_dir / "model.joblib").exists()
        assert (model_dir / "metrics.json").exists()


def test_prediction_consistency(config: TrainingPlatformConfig) -> None:
    from model_training.datasets import load_training_datasets, split_xy

    datasets = load_training_datasets(config)
    trainer = create_trainer(
        "dummy",
        config,
        load_model_config(config.configs_dir / "dummy.yaml"),
        datasets,
    )
    trainer.prepare()
    trainer.train()
    x, _ = split_xy(datasets.validation, datasets.feature_names, datasets.target_column)
    p1 = trainer.predict_proba(x)
    p2 = trainer.predict_proba(x)
    assert (p1 == p2).all()
