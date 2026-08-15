from __future__ import annotations

from pathlib import Path

from xgboost import XGBClassifier

from model_training.artifacts import save_model_artifacts
from model_training.trainer_base import TrainerBase
from model_training.utils import Timer, load_joblib


class XGBoostTrainer(TrainerBase):
    algorithm = "xgboost"

    def _build_model(self) -> None:
        hp = dict(self.model_config["hyperparameters"])
        if hp.pop("scale_pos_weight_from_metadata", False):
            hp["scale_pos_weight"] = float(
                self.datasets.preprocessing_metadata["scale_pos_weight"]
            )
        self.model = XGBClassifier(
            random_state=self.model_config["random_state"],
            **hp,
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
