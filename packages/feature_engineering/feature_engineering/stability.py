from __future__ import annotations

import pandas as pd

from feature_engineering._utils import bool_from_ohe


def build_stability_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    partner = bool_from_ohe(frame, "partner_Yes")
    dependents = bool_from_ohe(frame, "dependents_Yes")
    out["has_partner"] = partner.astype(int)
    out["has_dependents"] = dependents.astype(int)
    out["household_stability_score"] = partner.astype(int) + dependents.astype(int)
    out["no_partner_no_dependents"] = (~partner & ~dependents).astype(int)
    return out
