from __future__ import annotations

from typing import Any

from model_training.config import TrainingPlatformConfig
from model_training.utils import write_json


def build_global_registry(
    config: TrainingPlatformConfig,
    model_results: list[dict[str, Any]],
    best_model: str,
) -> dict[str, Any]:
    registry = {
        "platform_version": config.platform_version,
        "best_model": best_model,
        "primary_metric": config.primary_metric,
        "models": model_results,
    }
    write_json(config.models_dir / "model_registry.json", registry)
    return registry
