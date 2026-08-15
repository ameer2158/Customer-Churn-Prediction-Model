from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from feature_engineering._utils import bool_from_ohe, col_as_float, safe_divide


@dataclass
class BillingFitState:
    charge_quantiles: np.ndarray
    high_charge_threshold: float


def fit_billing(train: pd.DataFrame, high_charge_quantile: float) -> BillingFitState:
    charges = col_as_float(train, "monthly_charges")
    quantiles = np.quantile(charges, [0.33, 0.66, high_charge_quantile])
    return BillingFitState(
        charge_quantiles=quantiles,
        high_charge_threshold=float(quantiles[2]),
    )


def _percentile_from_train(sorted_charges: np.ndarray, values: pd.Series) -> pd.Series:
    idx = np.searchsorted(sorted_charges, values.to_numpy(), side="right")
    return pd.Series(idx / len(sorted_charges), index=values.index)


def build_billing_features(
    frame: pd.DataFrame,
    fit_state: BillingFitState,
    sorted_train_charges: np.ndarray,
) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    monthly = col_as_float(frame, "monthly_charges")
    total = col_as_float(frame, "total_charges")
    tenure = col_as_float(frame, "tenure")

    q33, q66, _ = fit_state.charge_quantiles
    out["monthly_charge_bucket"] = np.select(
        [monthly <= q33, monthly <= q66],
        [0, 1],
        default=2,
    ).astype(int)
    out["monthly_charge_percentile"] = _percentile_from_train(sorted_train_charges, monthly)
    out["total_charge_per_tenure"] = safe_divide(total, tenure)
    high = monthly >= fit_state.high_charge_threshold
    out["high_charge_new_customer"] = (high & (tenure <= 6)).astype(int)
    out["high_charge_month_to_month"] = (
        high & bool_from_ohe(frame, "contract_Month-to-month")
    ).astype(int)
    out["monthly_charge_to_total_charge_ratio"] = safe_divide(monthly, total)
    return out
