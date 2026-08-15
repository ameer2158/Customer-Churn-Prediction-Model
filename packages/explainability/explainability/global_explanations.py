from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from decision_policy.model_loader import LoadedLogisticModel
from explainability.coefficients import extract_coefficients, family_importance
from explainability.feature_labels import readable_label
from explainability.schemas import GlobalExplainability


def build_global_explainability(
    bundle: LoadedLogisticModel,
    version: str,
    model_version: str,
    feature_version: str,
) -> GlobalExplainability:
    coef_df, intercept = extract_coefficients(bundle)
    increasing = coef_df.nlargest(15, "coefficient").to_dict(orient="records")
    decreasing = coef_df.nsmallest(15, "coefficient").to_dict(orient="records")
    families = family_importance(coef_df)
    notes = [
        "Coefficients and odds ratios reflect model association on scaled features, not causal effects.",
        "One-hot categories should be read relative to omitted baseline levels within each encoder group.",
        f"Logistic intercept (log-odds bias term): {intercept:.4f}",
        "StandardScaler fitted during Model Training V1 affects coefficient scale vs raw inputs.",
    ]
    return GlobalExplainability(
        version=version,
        model_version=model_version,
        feature_set_version=feature_version,
        coefficients=coef_df.to_dict(orient="records"),
        top_churn_increasing=increasing,
        top_churn_decreasing=decreasing,
        feature_family_importance=families,
        notes=notes,
    )
