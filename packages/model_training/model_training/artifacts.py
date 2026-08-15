from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_training.utils import write_json


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_artifacts(
    model_dir: Path,
    model_obj: Any,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    config_snapshot: dict[str, Any],
    training_summary: dict[str, Any],
) -> dict[str, str]:
    model_dir.mkdir(parents=True, exist_ok=True)
    from model_training.utils import save_joblib

    model_path = model_dir / "model.joblib"
    save_joblib(model_path, model_obj)

    write_json(model_dir / "metadata.json", metadata)
    write_json(model_dir / "metrics.json", metrics)
    write_json(model_dir / "config_snapshot.json", config_snapshot)
    write_json(model_dir / "training_summary.json", training_summary)

    checksums = {
        "model.joblib": sha256_file(model_path),
        "metadata.json": sha256_file(model_dir / "metadata.json"),
        "metrics.json": sha256_file(model_dir / "metrics.json"),
        "config_snapshot.json": sha256_file(model_dir / "config_snapshot.json"),
        "training_summary.json": sha256_file(model_dir / "training_summary.json"),
    }
    write_json(model_dir / "checksums.json", checksums)
    return checksums
