from __future__ import annotations

import numpy as np
import pandas as pd

from feature_engineering_v1_3.utils import col_as_float


def tenure_stage_label(tenure: pd.Series) -> pd.Series:
    t = col_as_float(tenure.to_frame("tenure"), "tenure") if not isinstance(tenure, pd.Series) else tenure.astype(float)
    return pd.Series(
        np.select(
            [
                t <= 3,
                t <= 6,
                t <= 12,
                t <= 24,
                t <= 48,
            ],
            [
                "tenure_0_to_3",
                "tenure_4_to_6",
                "tenure_7_to_12",
                "tenure_13_to_24",
                "tenure_25_to_48",
            ],
            default="tenure_49_plus",
        ),
        index=t.index,
        dtype=object,
    )


def build_lifecycle_features(frame: pd.DataFrame) -> pd.DataFrame:
    tenure = col_as_float(frame, "tenure")
    out = pd.DataFrame(index=frame.index)
    out["tenure_0_to_3"] = (tenure <= 3).astype(int)
    out["tenure_4_to_6"] = ((tenure >= 4) & (tenure <= 6)).astype(int)
    out["tenure_7_to_12"] = ((tenure >= 7) & (tenure <= 12)).astype(int)
    out["tenure_13_to_24"] = ((tenure >= 13) & (tenure <= 24)).astype(int)
    out["tenure_25_to_48"] = ((tenure >= 25) & (tenure <= 48)).astype(int)
    out["tenure_49_plus"] = (tenure >= 49).astype(int)
    out["tenure_months_log1p"] = np.log1p(tenure)
    out["first_quarter_customer"] = (tenure <= 3).astype(int)
    out["first_year_customer"] = (tenure <= 12).astype(int)
    out["post_first_year_customer"] = (tenure > 12).astype(int)
    return out
