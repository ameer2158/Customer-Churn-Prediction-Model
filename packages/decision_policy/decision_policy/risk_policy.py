from __future__ import annotations

from typing import Any

import numpy as np


def build_risk_policy(
    validation_proba: np.ndarray,
    threshold: float,
    version: str,
    model_version: str,
    feature_version: str,
) -> dict[str, Any]:
    proba = np.asarray(validation_proba)
    flagged = proba[proba >= threshold]
    if len(flagged) == 0:
        q33 = q66 = threshold
    else:
        q33, q66 = np.quantile(flagged, [0.33, 0.66]).tolist()

    return {
        "version": version,
        "model_version": model_version,
        "feature_set_version": feature_version,
        "threshold": float(threshold),
        "derivation": (
            "Bands derived from validation probability distribution among customers at or above "
            "the selected threshold. Quantiles (33rd, 66th) of flagged validation scores define "
            "medium/high/critical boundaries."
        ),
        "levels": {
            "low": {
                "label": "low",
                "probability_range": [0.0, float(threshold)],
                "description": "Below intervention threshold; model association only.",
            },
            "medium": {
                "label": "medium",
                "probability_range": [float(threshold), float(q33)],
                "description": "At or above threshold but lower third of flagged validation scores.",
            },
            "high": {
                "label": "high",
                "probability_range": [float(q33), float(q66)],
                "description": "Middle third of flagged validation scores.",
            },
            "critical": {
                "label": "critical",
                "probability_range": [float(q66), 1.0],
                "description": "Top third of flagged validation scores on validation set.",
            },
        },
        "validation_flagged_count": int(len(flagged)),
        "validation_quantiles_among_flagged": {"q33": float(q33), "q66": float(q66)},
    }


def risk_level_from_policy(proba: float, policy: dict[str, Any]) -> str:
    threshold = policy["threshold"]
    if proba < threshold:
        return "low"
    levels = policy["levels"]
    if proba < levels["medium"]["probability_range"][1]:
        return "medium"
    if proba < levels["high"]["probability_range"][1]:
        return "high"
    return "critical"
