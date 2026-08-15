from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from model_training.artifacts import save_model_artifacts
from model_training.trainer_base import TrainerBase
from model_training.utils import Timer, load_joblib


class RandomForestTrainer(TrainerBase):
    algorithm = "random_forest"

    def _build_model(self) -> None:
        hp = self.model_config["hyperparameters"]
        self.model = RandomForestClassifier(
            n_estimators=hp["n_estimators"],
            max_depth=hp["max_depth"],
            min_samples_leaf=hp["min_samples_leaf"],
            class_weight=hp["class_weight"],
            n_jobs=hp["n_jobs"],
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
