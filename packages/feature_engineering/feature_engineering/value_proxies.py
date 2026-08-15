from __future__ import annotations

import pandas as pd

from feature_engineering._utils import col_as_float


def build_value_proxy_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    total = col_as_float(frame, "total_charges")
    monthly = col_as_float(frame, "monthly_charges")
    tenure = col_as_float(frame, "tenure")
    out["historical_revenue_proxy"] = total
    out["monthly_revenue_at_risk_proxy"] = monthly * (1 - (tenure >= 49).astype(float))
    out["tenure_charge_interaction"] = tenure * monthly
    return out
