from __future__ import annotations

from model_training.trainers.dummy_trainer import DummyTrainer
from model_training.trainers.logistic_trainer import LogisticTrainer
from model_training.trainers.random_forest_trainer import RandomForestTrainer
from model_training.trainers.xgboost_trainer import XGBoostTrainer

TRAINER_REGISTRY = {
    "dummy": DummyTrainer,
    "logistic": LogisticTrainer,
    "random_forest": RandomForestTrainer,
    "xgboost": XGBoostTrainer,
}


def create_trainer(algorithm: str, config, model_config, datasets):
    if algorithm not in TRAINER_REGISTRY:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return TRAINER_REGISTRY[algorithm](config, model_config, datasets)
