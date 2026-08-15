from __future__ import annotations

import pandas as pd

from feature_engineering_v1_3.fit_state import V13FitState
from feature_engineering_v1_3.utils import bool_from_ohe, col_as_float


def _risk_factor(frame: pd.DataFrame) -> pd.Series:
    m2m = bool_from_ohe(frame, "contract_Month-to-month").astype(float)
    electronic = bool_from_ohe(frame, "payment_method_Electronic check").astype(float)
    new_customer = (col_as_float(frame, "tenure") <= 6).astype(float)
    return ((m2m + electronic + new_customer) / 3.0).clip(0.0, 1.0)


def build_revenue_proxy_features(frame: pd.DataFrame, fit_state: V13FitState) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    monthly = col_as_float(frame, "monthly_charges")
    risk = _risk_factor(frame)

    out["monthly_revenue_at_risk"] = monthly * risk
    out["annualized_revenue_proxy"] = monthly * 12.0
    out["high_risk_high_revenue_customer"] = (
        out["monthly_revenue_at_risk"] >= fit_state.revenue_risk_threshold
    ).astype(int)
    out["revenue_priority_score"] = out["monthly_revenue_at_risk"] * (1.0 + risk)
    return out
