from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def clip_ratio(series: pd.Series) -> pd.Series:
    return series.clip(0.0, 1.0)


def group_key_from_ohe(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    present = [c for c in columns if c in frame.columns]
    if not present:
        return pd.Series("unknown", index=frame.index, dtype=object)
    subset = frame[present].astype(float)
    keys = subset.idxmax(axis=1)
    zero_rows = subset.sum(axis=1).eq(0)
    return keys.where(~zero_rows, "unknown")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
