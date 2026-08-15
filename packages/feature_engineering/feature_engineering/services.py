from __future__ import annotations

import pandas as pd

from feature_engineering.schema import ADDON_ENABLED_COLUMNS
from feature_engineering._utils import col_as_float


def build_service_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    addon = frame[ADDON_ENABLED_COLUMNS].astype(float) if all(
        c in frame.columns for c in ADDON_ENABLED_COLUMNS
    ) else pd.DataFrame(0, index=frame.index, columns=ADDON_ENABLED_COLUMNS)
    addon_count = addon.sum(axis=1)
    has_internet = col_as_float(frame, "has_internet_service")
    denominator = has_internet.replace(0, pd.NA)
    ratio = (addon_count / denominator).fillna(0.0)

    out["addon_count"] = addon_count.astype(int)
    out["addon_adoption_ratio"] = ratio
    out["has_no_addons"] = (addon_count == 0).astype(int)
    out["has_single_addon"] = (addon_count == 1).astype(int)
    out["has_many_addons"] = (addon_count >= 3).astype(int)
    out["is_fully_bundled"] = (addon_count == 6).astype(int)
    missing = (1 - col_as_float(frame, "online_security_enabled")) + (
        1 - col_as_float(frame, "tech_support_enabled")
    )
    out["missing_security_support_count"] = missing.astype(int)
    return out
