from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FeatureContribution:
    feature: str
    value: float | int | str
    contribution: float
    direction: str
    description: str
    source: str


@dataclass
class CustomerExplanation:
    customer_id: str
    churn_probability: float
    threshold: float
    predicted_risk: str
    predicted_class: int
    top_risk_drivers: list[FeatureContribution] = field(default_factory=list)
    top_protective_drivers: list[FeatureContribution] = field(default_factory=list)
    explanation_method: str = "coefficient_contribution"
    disclaimer: str = (
        "Associations from the logistic model only; not causal effects on churn."
    )

    def to_dict(self) -> dict[str, Any]:
        def _serialize_value(v: Any) -> Any:
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            return v

        def _fc(fc: FeatureContribution) -> dict[str, Any]:
            return {
                "feature": fc.feature,
                "value": _serialize_value(fc.value),
                "contribution": float(fc.contribution),
                "direction": fc.direction,
                "description": fc.description,
                "source": fc.source,
            }

        return {
            "customer_id": self.customer_id,
            "churn_probability": self.churn_probability,
            "threshold": self.threshold,
            "predicted_risk": self.predicted_risk,
            "predicted_class": self.predicted_class,
            "top_risk_drivers": [_fc(x) for x in self.top_risk_drivers],
            "top_protective_drivers": [_fc(x) for x in self.top_protective_drivers],
            "explanation_method": self.explanation_method,
            "disclaimer": self.disclaimer,
        }


@dataclass
class GlobalExplainability:
    version: str
    model_version: str
    feature_set_version: str
    coefficients: list[dict[str, Any]]
    top_churn_increasing: list[dict[str, Any]]
    top_churn_decreasing: list[dict[str, Any]]
    feature_family_importance: dict[str, float]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "model_version": self.model_version,
            "feature_set_version": self.feature_set_version,
            "coefficients": self.coefficients,
            "top_churn_increasing": self.top_churn_increasing,
            "top_churn_decreasing": self.top_churn_decreasing,
            "feature_family_importance": self.feature_family_importance,
            "notes": self.notes,
        }
