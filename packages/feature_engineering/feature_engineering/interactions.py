from __future__ import annotations

import pandas as pd

from feature_engineering._utils import bool_from_ohe, col_as_float


def build_internet_risk_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    fiber = bool_from_ohe(frame, "internet_service_Fiber optic")
    has_internet = col_as_float(frame, "has_internet_service").eq(1.0)
    sec = col_as_float(frame, "online_security_enabled").eq(1.0)
    tech = col_as_float(frame, "tech_support_enabled").eq(1.0)

    out["is_fiber_customer"] = fiber.astype(int)
    out["fiber_without_online_security"] = (fiber & ~sec).astype(int)
    out["fiber_without_tech_support"] = (fiber & ~tech).astype(int)
    out["fiber_without_security_or_support"] = (fiber & ~(sec & tech)).astype(int)
    out["internet_without_security"] = (has_internet & ~sec).astype(int)
    out["internet_without_tech_support"] = (has_internet & ~tech).astype(int)
    return out


def build_high_risk_interactions(
    frame: pd.DataFrame,
    billing_high_charge: pd.Series,
) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    m2m = bool_from_ohe(frame, "contract_Month-to-month")
    electronic = bool_from_ohe(frame, "payment_method_Electronic check")
    fiber = bool_from_ohe(frame, "internet_service_Fiber optic")
    tenure = col_as_float(frame, "tenure")
    new = tenure <= 6
    sec = col_as_float(frame, "online_security_enabled").eq(1.0)
    tech = col_as_float(frame, "tech_support_enabled").eq(1.0)

    out["risk_m2m_electronic_check"] = (m2m & electronic).astype(int)
    out["risk_new_customer_month_to_month"] = (new & m2m).astype(int)
    out["risk_new_customer_high_charge"] = (new & billing_high_charge).astype(int)
    out["risk_fiber_m2m"] = (fiber & m2m).astype(int)
    out["risk_fiber_m2m_electronic_check"] = (fiber & m2m & electronic).astype(int)
    out["risk_high_charge_without_support"] = (billing_high_charge & ~(sec & tech)).astype(int)
    return out
