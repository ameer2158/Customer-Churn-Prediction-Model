from __future__ import annotations

import pandas as pd

from feature_engineering_v1_3.fit_state import V13FitState
from feature_engineering_v1_3.utils import bool_from_ohe, col_as_float


def fit_value_mismatch_thresholds(
    train: pd.DataFrame,
    fit_state: V13FitState,
    cfg,
    addon_ratio: pd.Series,
) -> None:
    monthly = col_as_float(train, "monthly_charges")
    fit_state.high_price_threshold = float(monthly.quantile(cfg.high_charge_quantile))
    fit_state.low_addon_ratio_threshold = float(addon_ratio.quantile(cfg.low_addon_ratio_quantile))
    fit_state.high_charge_threshold = fit_state.high_price_threshold


def build_value_mismatch_features(
    frame: pd.DataFrame,
    fit_state: V13FitState,
    addon_ratio: pd.Series,
    high_relative_charge: pd.Series,
) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    monthly = col_as_float(frame, "monthly_charges")
    tenure = col_as_float(frame, "tenure")
    m2m = bool_from_ohe(frame, "contract_Month-to-month")
    fiber = bool_from_ohe(frame, "internet_service_Fiber optic")
    autopay = col_as_float(frame, "is_automatic_payment").eq(1.0)
    sec = col_as_float(frame, "online_security_enabled").eq(1.0)
    tech = col_as_float(frame, "tech_support_enabled").eq(1.0)
    commitment = col_as_float(frame, "contract_commitment_score")

    high_price = monthly >= fit_state.high_price_threshold
    low_addon = addon_ratio <= fit_state.low_addon_ratio_threshold
    early_lifecycle = tenure <= 12
    low_commitment = commitment <= 0.5

    out["high_price_low_addon_adoption"] = (high_price & low_addon).astype(int)
    out["high_price_no_security_support"] = (high_price & ~(sec & tech)).astype(int)
    out["fiber_low_bundle_depth"] = (fiber & low_addon).astype(int)
    out["expensive_month_to_month"] = (high_price & m2m).astype(int)
    out["premium_service_low_commitment"] = (fiber & (low_commitment | m2m)).astype(int)
    out["high_price_early_lifecycle"] = (high_price & early_lifecycle).astype(int)
    out["high_charge_without_autopay"] = (high_price & ~autopay).astype(int)
    return out
