from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from decision_policy.model_loader import LoadedLogisticModel, get_logistic_estimator
from explainability.coefficients import _scaled_matrix
from explainability.feature_labels import association_phrase, readable_label
from explainability.schemas import CustomerExplanation, FeatureContribution


def coefficient_contributions(
    bundle: LoadedLogisticModel,
    row: pd.Series,
) -> tuple[np.ndarray, list[str]]:
    x = row[bundle.feature_names].to_frame().T
    scaled = _scaled_matrix(bundle.model, x)
    clf = get_logistic_estimator(bundle.model)
    contribs = scaled.ravel() * clf.coef_.ravel()
    return contribs, bundle.feature_names


def explain_customer_coefficients(
    bundle: LoadedLogisticModel,
    row: pd.Series,
    churn_probability: float,
    threshold: float,
    risk_level: str,
    top_k: int = 5,
) -> CustomerExplanation:
    contribs, names = coefficient_contributions(bundle, row)
    pairs = list(zip(names, contribs, [row[n] for n in names]))
    risk_sorted = sorted(pairs, key=lambda t: t[1], reverse=True)
    protective_sorted = sorted(pairs, key=lambda t: t[1])

    def _to_fc(feature: str, value, contribution: float) -> FeatureContribution:
        direction = "increases_risk" if contribution > 0 else "decreases_risk"
        return FeatureContribution(
            feature=feature,
            value=value,
            contribution=float(contribution),
            direction=direction,
            description=association_phrase(direction, feature),
            source="coefficient_contribution",
        )

    y_pred = int(churn_probability >= threshold)
    return CustomerExplanation(
        customer_id=str(row[bundle.id_column]),
        churn_probability=float(churn_probability),
        threshold=float(threshold),
        predicted_risk=risk_level,
        predicted_class=y_pred,
        top_risk_drivers=[_to_fc(*t) for t in risk_sorted[:top_k] if t[1] > 0],
        top_protective_drivers=[_to_fc(*t) for t in protective_sorted[:top_k] if t[1] < 0],
        explanation_method="coefficient_contribution",
    )
