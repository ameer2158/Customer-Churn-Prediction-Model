from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_hardening.config import HardeningConfig
from model_hardening.cross_validation import _metrics, load_train_val_frames
from model_hardening.utils import write_json


def train_final_logistic_v1_1(config: HardeningConfig, reg_hp: dict) -> tuple[Any, dict[str, Any]]:
    train, val, names = load_train_val_frames(config)
    X_train, y_train = train[names], train[config.target_column].astype(int)
    X_val, y_val = val[names], val[config.target_column].astype(int)
    clf_kwargs = {
        k: v
        for k, v in reg_hp.items()
        if k in {"C", "penalty", "solver", "class_weight", "l1_ratio"}
    }
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=config.random_state, **clf_kwargs)),
        ]
    )
    model.fit(X_train, y_train)
    p_val = model.predict_proba(X_val)[:, 1]
    metrics = {
        "validation": _metrics(y_val.values, p_val),
        "train": _metrics(y_train.values, model.predict_proba(X_train)[:, 1]),
    }
    return model, metrics


def evaluate_calibration_v1_1(
    config: HardeningConfig,
    model,
    names: list[str],
) -> dict[str, Any]:
    from decision_policy.calibration import (
        apply_platt,
        fit_isotonic,
        platt_sigmoid_calibrate,
        select_calibration_method,
        summarize_calibration,
    )

    train, val, _ = load_train_val_frames(config)
    y_tr = train[config.target_column].astype(int).values
    y_va = val[config.target_column].astype(int).values
    p_tr = model.predict_proba(train[names])[:, 1]
    p_va = model.predict_proba(val[names])[:, 1]
    platt = platt_sigmoid_calibrate(p_tr, y_tr)
    iso = fit_isotonic(p_tr, y_tr)
    summaries = [
        summarize_calibration("native", y_va, p_va),
        summarize_calibration("sigmoid", y_va, apply_platt(platt, p_va)),
        summarize_calibration("isotonic", y_va, np.clip(iso.predict(p_va), 0, 1)),
    ]
    decision = select_calibration_method(summaries)
    return {"methods": summaries, "decision": decision, "selected_method": decision["selected_method"]}
