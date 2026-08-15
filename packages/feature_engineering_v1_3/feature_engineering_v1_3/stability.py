from __future__ import annotations

import pandas as pd

from feature_engineering_v1_3.utils import bool_from_ohe, col_as_float


def build_stability_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    partner = bool_from_ohe(frame, "partner_Yes")
    dependents = bool_from_ohe(frame, "dependents_Yes")
    m2m = bool_from_ohe(frame, "contract_Month-to-month")
    two_year = bool_from_ohe(frame, "contract_Two year")
    tenure = col_as_float(frame, "tenure")
    autopay = col_as_float(frame, "is_automatic_payment").eq(1.0)
    commitment = col_as_float(frame, "contract_commitment_score")
    household = col_as_float(frame, "household_stability_score")

    out["no_partner_month_to_month"] = (~partner & m2m).astype(int)
    out["no_dependents_month_to_month"] = (~dependents & m2m).astype(int)
    out["low_household_stability_new_customer"] = ((household <= 0) & (tenure <= 12)).astype(int)
    out["household_stability_long_contract"] = ((household >= 2) & two_year).astype(int)
    out["low_commitment_score"] = (commitment <= 0.5).astype(int)
    out["high_commitment_score"] = (commitment >= 1.5).astype(int)
    out["commitment_autopay_interaction"] = (commitment * autopay.astype(float)).astype(float)
    return out
