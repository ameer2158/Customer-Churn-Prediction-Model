from __future__ import annotations

import pandas as pd

from feature_engineering_v1_3.utils import bool_from_ohe, col_as_float


def build_interaction_features(
    frame: pd.DataFrame,
    high_charge: pd.Series,
    high_relative_charge: pd.Series,
) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    tenure = col_as_float(frame, "tenure")
    m2m = bool_from_ohe(frame, "contract_Month-to-month")
    two_year = bool_from_ohe(frame, "contract_Two year")
    electronic = bool_from_ohe(frame, "payment_method_Electronic check")
    autopay = col_as_float(frame, "is_automatic_payment").eq(1.0)

    new_customer = tenure <= 6
    first_year = tenure <= 12
    loyal = tenure >= 49
    long_contract = two_year

    out["new_customer_electronic_check"] = (new_customer & electronic).astype(int)
    out["first_year_month_to_month"] = (first_year & m2m).astype(int)
    out["loyal_customer_month_to_month"] = (loyal & m2m).astype(int)
    out["month_to_month_without_autopay"] = (m2m & ~autopay).astype(int)
    out["long_contract_with_autopay"] = (long_contract & autopay).astype(int)
    out["new_customer_without_autopay"] = (new_customer & ~autopay).astype(int)
    out["electronic_check_high_charge"] = (electronic & high_charge).astype(int)
    out["month_to_month_high_relative_charge"] = (m2m & high_relative_charge).astype(int)
    return out
