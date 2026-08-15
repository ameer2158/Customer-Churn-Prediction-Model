from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier

from model_training.artifacts import save_model_artifacts
from model_training.trainer_base import TrainerBase
from model_training.utils import Timer, load_joblib, save_joblib


class DummyTrainer(TrainerBase):
    algorithm = "dummy"

    def _build_model(self) -> None:
        hp = self.model_config["hyperparameters"]
        self.model = DummyClassifier(
            strategy=hp["strategy"],
            random_state=self.model_config["random_state"],
        )

    def train(self) -> None:
        timer = Timer()
        self.model.fit(self._x_train, self._y_train)
        self._training_seconds = timer.stop()

    def save(self, model_dir: Path) -> None:
        metrics = {
            "train": self.evaluate("train"),
            "validation": self.evaluate("validation"),
            "test": self.evaluate("test"),
        }
        save_model_artifacts(
            model_dir,
            self.model,
            self.metadata(),
            metrics,
            self.model_config,
            {"training_seconds": self._training_seconds},
        )

    @classmethod
    def load(cls, model_dir: Path, config, datasets):
        inst = cls(config, {}, datasets)
        inst.model = load_joblib(model_dir / "model.joblib")
        return inst
