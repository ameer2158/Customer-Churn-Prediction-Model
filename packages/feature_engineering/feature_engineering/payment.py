from __future__ import annotations

import pandas as pd

from feature_engineering._utils import bool_from_ohe


def build_payment_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    auto = (
        bool_from_ohe(frame, "payment_method_Credit card (automatic)")
        | bool_from_ohe(frame, "payment_method_Bank transfer (automatic)")
    )
    electronic = bool_from_ohe(frame, "payment_method_Electronic check")
    mailed = bool_from_ohe(frame, "payment_method_Mailed check")
    out["is_automatic_payment"] = auto.astype(int)
    out["is_electronic_check"] = electronic.astype(int)
    friction = electronic.astype(int) * 1.0 + mailed.astype(int) * 0.5
    out["payment_friction_score"] = friction
    return out
