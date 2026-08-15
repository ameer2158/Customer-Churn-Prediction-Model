from __future__ import annotations

import pandas as pd

from preprocessing.config import PreprocessingConfig


def get_model_feature_matrix(
    frame: pd.DataFrame,
    feature_names: list[str],
    config: PreprocessingConfig,
) -> pd.DataFrame:
    """Return model-ready features; excludes identifier, target, fairness columns."""
    forbidden = set(config.excluded_model_columns)
    leaked = forbidden & set(feature_names)
    if leaked:
        raise ValueError(f"Model feature list must not include excluded columns: {sorted(leaked)}")
    return frame.loc[:, feature_names].copy()
