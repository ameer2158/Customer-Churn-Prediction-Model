from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_optimization.scaling import CONTINUOUS_FEATURES, split_continuous_binary


class FeatureScaleTransformer(BaseEstimator, TransformerMixin):
    """Fit scaler inside each CV fold; preserve feature order."""

    def __init__(self, scale_mode: str = "all", feature_names: list[str] | None = None):
        self.scale_mode = scale_mode
        self.feature_names = feature_names

    def fit(self, X, y=None):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names)
        self.feature_names_ = list(self.feature_names or frame.columns)
        cont, binary = split_continuous_binary(self.feature_names_)
        if self.scale_mode == "all":
            self.transformer_ = ColumnTransformer(
                [("all", StandardScaler(), self.feature_names_)],
                remainder="drop",
                verbose_feature_names_out=False,
            )
        else:
            transformers = []
            if cont:
                transformers.append(("cont", StandardScaler(), cont))
            if binary:
                transformers.append(("bin", "passthrough", binary))
            self.transformer_ = ColumnTransformer(
                transformers,
                remainder="drop",
                verbose_feature_names_out=False,
            )
        self.transformer_.fit(frame[self.feature_names_])
        return self

    def transform(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_)
        return self.transformer_.transform(frame[self.feature_names_])


def build_tuning_pipeline(
    feature_names: list[str],
    random_state: int,
    max_iter: int,
) -> Pipeline:
    return Pipeline(
        [
            ("scale", FeatureScaleTransformer(feature_names=feature_names)),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


def fit_with_convergence_tracking(pipeline: Pipeline, X, y) -> tuple[Pipeline, bool, list[str]]:
    msgs: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(X, y)
        for w in caught:
            if "converge" in str(w.message).lower():
                msgs.append(str(w.message))
    converged = len(msgs) == 0
    return pipeline, converged, msgs
