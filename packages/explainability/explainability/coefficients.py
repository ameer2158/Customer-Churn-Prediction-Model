from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from decision_policy.model_loader import LoadedLogisticModel, get_logistic_estimator
from explainability.feature_labels import feature_family, readable_label


def _scaled_matrix(model: object, x: pd.DataFrame) -> np.ndarray:
    if isinstance(model, Pipeline):
        scaler = model.named_steps["scaler"]
        return scaler.transform(x)
    return x.values


def extract_coefficients(bundle: LoadedLogisticModel) -> pd.DataFrame:
    clf = get_logistic_estimator(bundle.model)
    coef = clf.coef_.ravel()
    intercept = float(clf.intercept_[0])
    rows = []
    for name, c in zip(bundle.feature_names, coef):
        odds_ratio = float(np.exp(c))
        rows.append(
            {
                "feature": name,
                "coefficient": float(c),
                "sign": "positive" if c > 0 else "negative" if c < 0 else "zero",
                "abs_coefficient": float(abs(c)),
                "odds_ratio": odds_ratio,
                "readable_label": readable_label(name),
                "family": feature_family(name),
            }
        )
    return pd.DataFrame(rows), intercept


def global_explainability_table(bundle: LoadedLogisticModel) -> tuple[pd.DataFrame, float]:
    return extract_coefficients(bundle)


def family_importance(coef_df: pd.DataFrame) -> dict[str, float]:
    grouped = coef_df.groupby("family")["abs_coefficient"].sum()
    total = grouped.sum() or 1.0
    return {k: float(v / total) for k, v in grouped.items()}
