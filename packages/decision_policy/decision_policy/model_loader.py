from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from decision_policy.config import DecisionPolicyConfig


@dataclass(frozen=True)
class LoadedLogisticModel:
    model: object
    feature_names: list[str]
    target_column: str
    id_column: str
    inference_contract: dict


def load_selected_model(config: DecisionPolicyConfig) -> LoadedLogisticModel:
    model_dir = config.model_dir
    contract = json.loads((model_dir / "inference_contract.json").read_text())
    feature_names = contract["feature_names"]
    model = joblib.load(model_dir / "model.joblib")
    return LoadedLogisticModel(
        model=model,
        feature_names=feature_names,
        target_column=contract.get("target_column", config.target_column),
        id_column=config.id_column,
        inference_contract=contract,
    )


def predict_proba(model_bundle: LoadedLogisticModel, frame: pd.DataFrame) -> np.ndarray:
    x = frame.loc[:, model_bundle.feature_names]
    proba = model_bundle.model.predict_proba(x)[:, 1]
    return np.clip(proba, 0.0, 1.0)


def get_logistic_estimator(model: object):
    if isinstance(model, Pipeline):
        return model.named_steps["clf"]
    return model
