from __future__ import annotations

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_training.artifacts import save_model_artifacts
from model_training.trainer_base import TrainerBase
from model_training.utils import Timer, load_joblib


class LogisticTrainer(TrainerBase):
    algorithm = "logistic"

    def _build_model(self) -> None:
        hp = self.model_config["hyperparameters"]
        lr = LogisticRegression(
            max_iter=hp["max_iter"],
            class_weight=hp["class_weight"],
            C=hp["C"],
            solver=hp["solver"],
            random_state=self.model_config["random_state"],
        )
        if hp.get("use_standard_scaler", False):
            self.model = Pipeline([("scaler", StandardScaler()), ("clf", lr)])
        else:
            self.model = lr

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
