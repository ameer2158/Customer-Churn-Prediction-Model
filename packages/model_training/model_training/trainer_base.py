from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from model_training.calibration import apply_calibration
from model_training.config import TrainingPlatformConfig
from model_training.datasets import TrainingDatasetBundle, split_xy
from model_training.metrics import compute_metrics


class TrainerBase(ABC):
    algorithm: str

    def __init__(
        self,
        config: TrainingPlatformConfig,
        model_config: dict[str, Any],
        datasets: TrainingDatasetBundle,
    ) -> None:
        self.platform_config = config
        self.model_config = model_config
        self.datasets = datasets
        self.model = None
        self._x_train: pd.DataFrame | None = None
        self._y_train: pd.Series | None = None
        self._training_seconds: float = 0.0
        self._calibrator = None

    def prepare(self) -> None:
        feature_names = self.datasets.feature_names
        target = self.datasets.target_column
        self._x_train, self._y_train = split_xy(self.datasets.train, feature_names, target)
        self._build_model()

    @abstractmethod
    def _build_model(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def train(self) -> None:
        raise NotImplementedError

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained")
        return self.model.predict(x)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained")
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(x)[:, 1]
        else:
            proba = self.model.predict(x).astype(float)
        return apply_calibration(proba, self._calibrator, self.model_config.get("calibration", "none"))

    def evaluate(self, split: str) -> dict[str, Any]:
        frame = {
            "train": self.datasets.train,
            "validation": self.datasets.validation,
            "test": self.datasets.test,
        }[split]
        x, y = split_xy(frame, self.datasets.feature_names, self.datasets.target_column)
        y_pred = self.predict(x)
        y_proba = self.predict_proba(x)
        return compute_metrics(y, y_pred, y_proba)

    def metadata(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "display_name": self.model_config.get("display_name", self.algorithm),
            "platform_version": self.platform_config.platform_version,
            "feature_set_version": self.platform_config.feature_set_version,
            "preprocessing_version": self.platform_config.preprocessing_version,
            "random_state": self.model_config.get("random_state", self.platform_config.random_state),
            "calibration": self.model_config.get("calibration", "none"),
            "hyperparameters": self.model_config.get("hyperparameters", {}),
            "training_seconds": self._training_seconds,
        }

    @abstractmethod
    def save(self, model_dir) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, model_dir, config: TrainingPlatformConfig, datasets: TrainingDatasetBundle):
        raise NotImplementedError
