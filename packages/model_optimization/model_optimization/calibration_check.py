from __future__ import annotations

from typing import Any

import numpy as np
from decision_policy.calibration import (
    apply_platt,
    platt_sigmoid_calibrate,
    select_calibration_method,
    summarize_calibration,
)
from sklearn.isotonic import IsotonicRegression


def check_calibration(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
) -> dict[str, Any]:
    p_tr = model.predict_proba(X_train)[:, 1]
    p_va = model.predict_proba(X_val)[:, 1]
    platt = platt_sigmoid_calibrate(p_tr, y_train)
    summaries = [
        summarize_calibration("native", y_val, p_va),
        summarize_calibration("sigmoid", y_val, apply_platt(platt, p_va)),
    ]
    decision = select_calibration_method(summaries)
    return {
        "methods": summaries,
        "decision": decision,
        "selected_method": decision["selected_method"],
        "platt": platt if decision["selected_method"] == "sigmoid" else None,
    }
