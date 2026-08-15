from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_preprocessing_artifacts(preprocessing_dir: Path) -> dict[str, str]:
    required = [
        "train.parquet",
        "validation.parquet",
        "test.parquet",
        "preprocessing_metadata.json",
        "feature_schema.json",
        "split_manifest.json",
    ]
    checksums = {}
    for name in required:
        path = preprocessing_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing preprocessing artifact: {path}")
        checksums[name] = sha256_file(path)
    meta = json.loads((preprocessing_dir / "preprocessing_metadata.json").read_text())
    for name, expected in meta.get("artifact_checksums", {}).items():
        if name in {"train.parquet", "validation.parquet", "test.parquet"}:
            actual = checksums.get(name)
            if actual and actual != expected:
                raise ValueError(f"Preprocessing artifact changed: {name}")
    return checksums
