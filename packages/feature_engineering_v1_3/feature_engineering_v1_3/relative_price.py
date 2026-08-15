from __future__ import annotations

import pandas as pd

from feature_engineering_v1_3.config import CONTRACT_COLUMNS, INTERNET_SERVICE_COLUMNS
from feature_engineering_v1_3.fit_state import GroupStats, V13FitState
from feature_engineering_v1_3.lifecycle import tenure_stage_label
from feature_engineering_v1_3.utils import col_as_float, group_key_from_ohe, safe_divide


def _fit_group_stats(charges: pd.Series, groups: pd.Series) -> GroupStats:
    stats = GroupStats(
        global_mean=float(charges.mean()),
        global_median=float(charges.median()),
    )
    for key, grp in charges.groupby(groups):
        stats.means[str(key)] = float(grp.mean())
        stats.medians[str(key)] = float(grp.median())
    return stats


def fit_relative_price(train: pd.DataFrame) -> V13FitState:
    charges = col_as_float(train, "monthly_charges")
    contract_key = group_key_from_ohe(train, CONTRACT_COLUMNS)
    internet_key = group_key_from_ohe(train, INTERNET_SERVICE_COLUMNS)
    tenure_key = tenure_stage_label(col_as_float(train, "tenure"))
    peer_key = contract_key.astype(str) + "|" + internet_key.astype(str) + "|" + tenure_key.astype(str)

    state = V13FitState(
        contract_stats=_fit_group_stats(charges, contract_key),
        internet_stats=_fit_group_stats(charges, internet_key),
        tenure_stage_stats=_fit_group_stats(charges, tenure_key),
        peer_group_stats=_fit_group_stats(charges, peer_key),
        sorted_train_monthly_charges=charges.sort_values().to_numpy(),
    )
    return state


def _lookup(series: pd.Series, stats: GroupStats, kind: str) -> pd.Series:
    mapping = stats.means if kind == "mean" else stats.medians
    fallback = stats.global_mean if kind == "mean" else stats.global_median
    return series.map(mapping).fillna(fallback)


def build_relative_price_features(frame: pd.DataFrame, fit_state: V13FitState) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    monthly = col_as_float(frame, "monthly_charges")
    contract_key = group_key_from_ohe(frame, CONTRACT_COLUMNS)
    internet_key = group_key_from_ohe(frame, INTERNET_SERVICE_COLUMNS)
    tenure_key = tenure_stage_label(col_as_float(frame, "tenure"))
    peer_key = contract_key.astype(str) + "|" + internet_key.astype(str) + "|" + tenure_key.astype(str)

    contract_mean = _lookup(contract_key, fit_state.contract_stats, "mean")
    contract_median = _lookup(contract_key, fit_state.contract_stats, "median")
    internet_mean = _lookup(internet_key, fit_state.internet_stats, "mean")
    internet_median = _lookup(internet_key, fit_state.internet_stats, "median")
    tenure_mean = _lookup(tenure_key, fit_state.tenure_stage_stats, "mean")
    peer_median = _lookup(peer_key, fit_state.peer_group_stats, "median")

    out["monthly_charge_vs_contract_mean"] = safe_divide(monthly, contract_mean)
    out["monthly_charge_vs_contract_median"] = safe_divide(monthly, contract_median)
    out["monthly_charge_vs_internet_service_mean"] = safe_divide(monthly, internet_mean)
    out["monthly_charge_vs_internet_service_median"] = safe_divide(monthly, internet_median)
    out["monthly_charge_vs_tenure_stage_mean"] = safe_divide(monthly, tenure_mean)
    out["monthly_charge_relative_to_peer_group"] = safe_divide(monthly, peer_median)
    out["is_expensive_within_contract"] = (monthly > contract_median).astype(int)
    out["is_expensive_within_internet_type"] = (monthly > internet_median).astype(int)
    return out
