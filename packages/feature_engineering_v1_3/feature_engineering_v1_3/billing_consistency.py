from __future__ import annotations

import numpy as np
import pandas as pd

from feature_engineering_v1_3.fit_state import V13FitState
from feature_engineering_v1_3.utils import col_as_float, safe_divide


def fit_billing_thresholds(train: pd.DataFrame, fit_state: V13FitState, cfg) -> None:
    monthly = col_as_float(train, "monthly_charges")
    tenure = col_as_float(train, "tenure")
    total = col_as_float(train, "total_charges")
    expected = monthly * tenure
    gap_ratio = safe_divide(total - expected, expected.replace(0, np.nan).fillna(1.0))
    fit_state.billing_gap_low_threshold = float(gap_ratio.quantile(cfg.billing_gap_low_quantile))
    fit_state.billing_gap_high_threshold = float(gap_ratio.quantile(cfg.billing_gap_high_quantile))


def build_billing_consistency_features(frame: pd.DataFrame, fit_state: V13FitState) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    monthly = col_as_float(frame, "monthly_charges")
    tenure = col_as_float(frame, "tenure")
    total = col_as_float(frame, "total_charges")

    expected = monthly * tenure
    gap = total - expected
    gap_abs = gap.abs()
    gap_ratio = safe_divide(gap, expected.replace(0, np.nan).fillna(0.0))

    out["expected_total_charges_proxy"] = expected
    out["total_charge_gap"] = gap
    out["total_charge_gap_abs"] = gap_abs
    out["total_charge_gap_ratio"] = gap_ratio
    out["billing_consistency_score"] = (1.0 - gap_ratio.abs().clip(0.0, 1.0)).clip(0.0, 1.0)
    out["unusually_low_total_for_tenure"] = (
        gap_ratio <= fit_state.billing_gap_low_threshold
    ).astype(int)
    out["unusually_high_total_for_tenure"] = (
        gap_ratio >= fit_state.billing_gap_high_threshold
    ).astype(int)
    return out
