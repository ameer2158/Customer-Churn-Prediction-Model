from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.schema import RAW_COLUMNS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_raw_metadata(metadata_path: Path) -> dict[str, Any]:
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def verify_raw_checksum(raw_csv_path: Path, metadata_path: Path) -> str:
    metadata = load_raw_metadata(metadata_path)
    expected = metadata["integrity"]["checksum"]
    actual = sha256_file(raw_csv_path)
    if actual != expected:
        raise ValueError(
            "Raw checksum mismatch — frozen dataset may have been modified.\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}"
        )
    return actual


def load_raw_clone(raw_csv_path: Path) -> pd.DataFrame:
    """Read-only load; returns an in-memory clone."""
    frame = pd.read_csv(raw_csv_path)
    return frame.copy(deep=True)


def validate_raw_schema(frame: pd.DataFrame) -> None:
    missing = [col for col in RAW_COLUMNS if col not in frame.columns]
    extra = [col for col in frame.columns if col not in RAW_COLUMNS]
    if missing:
        raise ValueError(f"Raw schema missing columns: {missing}")
    if extra:
        raise ValueError(f"Raw schema has unexpected columns: {extra}")
    if len(frame) == 0:
        raise ValueError("Raw dataset is empty")
