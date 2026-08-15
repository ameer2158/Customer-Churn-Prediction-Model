from __future__ import annotations

import numpy as np
import pandas as pd

from decision_policy.model_loader import LoadedLogisticModel, get_logistic_estimator
from explainability.coefficients import _scaled_matrix
from explainability.feature_labels import association_phrase
from explainability.schemas import FeatureContribution


def shap_contributions(
    bundle: LoadedLogisticModel,
    row: pd.Series,
    background: pd.DataFrame | None = None,
) -> np.ndarray | None:
    try:
        import shap
    except ImportError:
        return None

    x = row[bundle.feature_names].to_frame().T
    scaled = _scaled_matrix(bundle.model, x)
    clf = get_logistic_estimator(bundle.model)
    if background is not None and len(background) > 1:
        bg = _scaled_matrix(bundle.model, background)
    else:
        bg = scaled
    explainer = shap.LinearExplainer(clf, bg, feature_perturbation="interventional")
    shap_values = explainer.shap_values(scaled)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    return np.asarray(shap_values).ravel()


def shap_feature_contributions(
    bundle: LoadedLogisticModel,
    row: pd.Series,
    top_k: int = 5,
    background: pd.DataFrame | None = None,
) -> tuple[list[FeatureContribution], list[FeatureContribution]] | None:
    values = shap_contributions(bundle, row, background=background)
    if values is None:
        return None
    pairs = list(zip(bundle.feature_names, values, [row[n] for n in bundle.feature_names]))
    risk = []
    prot = []
    for feature, contrib, value in sorted(pairs, key=lambda t: t[1], reverse=True):
        if contrib > 0 and len(risk) < top_k:
            risk.append(
                FeatureContribution(
                    feature=feature,
                    value=value,
                    contribution=float(contrib),
                    direction="increases_risk",
                    description=association_phrase("increases_risk", feature),
                    source="shap",
                )
            )
    for feature, contrib, value in sorted(pairs, key=lambda t: t[1]):
        if contrib < 0 and len(prot) < top_k:
            prot.append(
                FeatureContribution(
                    feature=feature,
                    value=value,
                    contribution=float(contrib),
                    direction="decreases_risk",
                    description=association_phrase("decreases_risk", feature),
                    source="shap",
                )
            )
    return risk, prot
