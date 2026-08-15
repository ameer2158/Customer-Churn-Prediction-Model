from __future__ import annotations

import numpy as np
import pandas as pd


def col_as_float(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(0.0, index=frame.index, dtype=float)
    return frame[name].astype(float)


def bool_from_ohe(frame: pd.DataFrame, column: str) -> pd.Series:
    return col_as_float(frame, column).eq(1.0)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.replace(0, np.nan)
    out = numerator / denom
    return out.fillna(0.0).replace([np.inf, -np.inf], 0.0)
