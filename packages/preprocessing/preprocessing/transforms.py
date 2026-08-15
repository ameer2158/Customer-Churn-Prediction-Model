from __future__ import annotations

import pandas as pd

from preprocessing.schema import ADDON_COLUMNS, COLUMN_RENAME_MAP


class TotalChargesPolicyViolation(Exception):
    """Raised when missing TotalCharges appears outside tenure=0."""


def normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.rename(columns=COLUMN_RENAME_MAP)
    return out.loc[:, list(COLUMN_RENAME_MAP.values())].copy()


def convert_total_charges(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    raw = out["total_charges"].astype(str).str.strip()
    missing_mask = raw.eq("") | out["total_charges"].isna()
    if missing_mask.any():
        invalid = out.loc[missing_mask & (out["tenure"] != 0)]
        if not invalid.empty:
            raise TotalChargesPolicyViolation(
                f"Found {len(invalid)} rows with missing total_charges and tenure != 0"
            )
    out["total_charges_was_missing"] = missing_mask.astype(int)
    out["total_charges"] = pd.to_numeric(out["total_charges"], errors="coerce")
    out.loc[missing_mask, "total_charges"] = 0.0
    out["total_charges"] = out["total_charges"].astype(float)
    return out


def encode_target(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    mapping = {"Yes": 1, "No": 0}
    unknown = set(out["churn_raw"].unique()) - set(mapping.keys())
    if unknown:
        raise ValueError(f"Unexpected churn_raw values: {sorted(unknown)}")
    out["churn"] = out["churn_raw"].map(mapping).astype(int)
    out = out.drop(columns=["churn_raw"])
    return out


def _addon_enabled(series: pd.Series) -> pd.Series:
    return series.eq("Yes").astype(int)


def create_service_availability_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    has_internet = out["internet_service"].ne("No")
    out["has_internet_service"] = has_internet.astype(int)

    mapping = {
        "online_security": "online_security_enabled",
        "online_backup": "online_backup_enabled",
        "device_protection": "device_protection_enabled",
        "tech_support": "tech_support_enabled",
        "streaming_tv": "streaming_tv_enabled",
        "streaming_movies": "streaming_movies_enabled",
    }
    for source, target in mapping.items():
        enabled = out[source].eq("Yes")
        out[target] = enabled.astype(int)
        # No internet service -> all add-ons disabled
        out.loc[~has_internet, target] = 0

    return out


def apply_core_preprocessing(clone: pd.DataFrame) -> pd.DataFrame:
    """Approved preprocessing transformations before encoding/split."""
    frame = normalize_column_names(clone)
    frame = convert_total_charges(frame)
    frame = encode_target(frame)
    frame = create_service_availability_features(frame)
    # Drop raw add-on categoricals — semantics preserved in service flags
    frame = frame.drop(columns=ADDON_COLUMNS)
    return frame.reset_index(drop=True)
