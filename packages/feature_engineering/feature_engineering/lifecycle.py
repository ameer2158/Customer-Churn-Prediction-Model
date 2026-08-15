from __future__ import annotations

import numpy as np
import pandas as pd

from feature_engineering.config import FeatureEngineeringConfig
from feature_engineering._utils import col_as_float


def build_lifecycle_features(frame: pd.DataFrame, cfg: FeatureEngineeringConfig) -> pd.DataFrame:
    tenure = col_as_float(frame, "tenure")
    out = pd.DataFrame(index=frame.index)
    out["is_new_customer"] = (tenure <= cfg.tenure_new_max).astype(int)
    out["is_early_stage_customer"] = (
        (tenure >= cfg.tenure_new_max + 1) & (tenure <= cfg.tenure_early_max)
    ).astype(int)
    out["is_established_customer"] = (
        (tenure >= cfg.tenure_early_max + 1) & (tenure <= cfg.tenure_loyal_min - 1)
    ).astype(int)
    out["is_loyal_customer"] = (tenure >= cfg.tenure_loyal_min).astype(int)
    bucket = np.select(
        [
            tenure <= cfg.tenure_new_max,
            tenure <= cfg.tenure_early_max,
            tenure <= cfg.tenure_loyal_min - 1,
        ],
        [0, 1, 2],
        default=3,
    )
    out["tenure_bucket"] = bucket.astype(int)
    out["tenure_log"] = np.log1p(tenure)
    return out
