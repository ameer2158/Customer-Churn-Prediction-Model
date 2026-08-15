from __future__ import annotations

from pathlib import Path

from model_training.config import TrainingPlatformConfig
from model_training.experiment import TrainingExperimentV1


def run_model_training_v1(project_root: Path | None = None) -> None:
    root = project_root or Path.cwd()
    config = TrainingPlatformConfig.from_project_root(root)
    result = TrainingExperimentV1(config).run()
    print(f"Model Training V1 complete. Best model: {result['best_model']}")


if __name__ == "__main__":
    run_model_training_v1()
