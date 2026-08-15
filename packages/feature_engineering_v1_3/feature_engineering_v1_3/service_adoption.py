from __future__ import annotations

import pandas as pd

from feature_engineering_v1_3.config import (
    ADDON_COLUMNS,
    ESSENTIAL_ADDON_COLUMNS,
    PREMIUM_ADDON_COLUMNS,
)
from feature_engineering_v1_3.utils import clip_ratio, col_as_float, safe_divide


def _addon_matrix(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    present = [c for c in columns if c in frame.columns]
    if not present:
        return pd.DataFrame(0.0, index=frame.index, columns=columns)
    return frame[present].astype(float)


def build_service_adoption_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    has_internet = col_as_float(frame, "has_internet_service").eq(1.0)
    all_addons = _addon_matrix(frame, ADDON_COLUMNS)
    essential = _addon_matrix(frame, ESSENTIAL_ADDON_COLUMNS)
    premium = _addon_matrix(frame, PREMIUM_ADDON_COLUMNS)

    available_count = has_internet.astype(float) * len(ADDON_COLUMNS)
    addon_count = all_addons.sum(axis=1)
    essential_count = essential.sum(axis=1)
    premium_count = premium.sum(axis=1)

    out["addon_count_available_services"] = addon_count.where(has_internet, 0.0)
    out["addon_adoption_ratio_available"] = clip_ratio(
        safe_divide(addon_count, available_count.replace(0, pd.NA).fillna(0.0))
    )
    out["essential_addon_count"] = essential_count.astype(float)
    out["premium_addon_count"] = premium_count.astype(float)
    sec = col_as_float(frame, "online_security_enabled").eq(1.0)
    tech = col_as_float(frame, "tech_support_enabled").eq(1.0)
    tv = col_as_float(frame, "streaming_tv_enabled").eq(1.0)
    movies = col_as_float(frame, "streaming_movies_enabled").eq(1.0)

    out["security_support_bundle"] = (sec & tech).astype(int)
    out["entertainment_bundle"] = (tv & movies).astype(int)
    out["no_security_and_no_support"] = (has_internet & ~sec & ~tech).astype(int)
    out["partial_bundle_customer"] = (
        has_internet & (addon_count >= 1) & (addon_count < len(ADDON_COLUMNS))
    ).astype(int)
    out["deeply_bundled_customer"] = (
        has_internet & (addon_count >= len(ADDON_COLUMNS) - 1)
    ).astype(int)
    out["internet_service_without_any_addon"] = (has_internet & (addon_count == 0)).astype(int)
    return out
