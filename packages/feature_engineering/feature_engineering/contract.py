from __future__ import annotations

import pandas as pd

from feature_engineering._utils import bool_from_ohe


def build_contract_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    m2m = bool_from_ohe(frame, "contract_Month-to-month")
    one = bool_from_ohe(frame, "contract_One year")
    two = bool_from_ohe(frame, "contract_Two year")
    out["is_month_to_month"] = m2m.astype(int)
    out["is_one_year_contract"] = one.astype(int)
    out["is_two_year_contract"] = two.astype(int)
    out["is_long_term_contract"] = two.astype(int)
    out["contract_commitment_score"] = (
        m2m.astype(int) * 0 + one.astype(int) * 1 + two.astype(int) * 2
    )
    return out
