from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from model_hardening.config import HardeningConfig
from model_hardening.utils import write_json


def _scaled_row(model, row: pd.Series, feature_names: list[str]) -> np.ndarray:
    x = row[feature_names].to_frame().T
    if isinstance(model, Pipeline):
        return model.named_steps["scaler"].transform(x).ravel()
    return x.values.ravel()


def explain_with_consistency(
    config: HardeningConfig,
    model,
    feature_names: list[str],
    row: pd.Series,
    threshold: float,
    top_k: int = 5,
) -> dict[str, Any]:
    from explainability.feature_labels import association_phrase, readable_label
    from explainability.validation import assert_no_sensitive_features

    assert_no_sensitive_features(feature_names)
    x = row[feature_names].to_frame().T
    proba = float(model.predict_proba(x)[0, 1])
    clf = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    scaled = _scaled_row(model, row, feature_names)
    contribs = scaled * clf.coef_.ravel()
    intercept = float(clf.intercept_[0])
    logit = intercept + float(contribs.sum())
    recon = 1 / (1 + np.exp(-logit))
    seen = set()
    drivers = []
    for name, val, c in sorted(zip(feature_names, row[feature_names], contribs), key=lambda t: -t[2]):
        if c <= 0 or len(drivers) >= top_k:
            continue
        if name in seen:
            continue
        seen.add(name)
        drivers.append(
            {
                "feature": name,
                "value": float(val),
                "contribution": float(c),
                "direction": "increases_risk",
                "description": association_phrase("increases_risk", name),
                "readable_label": readable_label(name),
            }
        )
    protective = []
    for name, val, c in sorted(zip(feature_names, row[feature_names], contribs), key=lambda t: t[2]):
        if c >= 0 or len(protective) >= top_k:
            continue
        if name in seen and name not in {p["feature"] for p in protective}:
            pass
        protective.append(
            {
                "feature": name,
                "value": float(val),
                "contribution": float(c),
                "direction": "decreases_risk",
                "description": association_phrase("decreases_risk", name),
            }
        )
    return {
        "customer_id": str(row[config.id_column]),
        "churn_probability": proba,
        "threshold": threshold,
        "predicted_class": int(proba >= threshold),
        "top_risk_drivers": drivers,
        "top_protective_drivers": protective,
        "consistency": {
            "logit_reconstructed": logit,
            "probability_from_logit": float(recon),
            "probability_delta": float(abs(recon - proba)),
            "contributions_sum": float(contribs.sum()),
        },
        "limitations": "Logistic association only; multicollinearity may shift individual term directions.",
        "disclaimer": "This feature increased or decreased the model's estimated churn risk (not causal).",
    }


def build_customer_examples_v1_1(
    config: HardeningConfig,
    model,
    val: pd.DataFrame,
    feature_names: list[str],
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y = val[config.target_column].astype(int).values
    y_pred = (y_proba >= threshold).astype(int)
    idx = {
        "true_positive": int(np.where((y == 1) & (y_pred == 1))[0][0]),
        "true_negative": int(np.where((y == 0) & (y_pred == 0))[0][0]),
        "false_positive": int(np.where((y == 0) & (y_pred == 1))[0][0]),
        "false_negative": int(np.where((y == 1) & (y_pred == 0))[0][0]),
        "high_risk": int(np.argmax(y_proba)),
        "low_risk": int(np.argmin(y_proba)),
    }
    out = {}
    out_dir = config.reports_dir / "customer_explanations_v1_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, i in idx.items():
        exp = explain_with_consistency(config, model, feature_names, val.iloc[i], threshold)
        write_json(out_dir / f"{label}.json", exp)
        out[label] = exp
    return out
