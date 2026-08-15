from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TrainingPlatformConfig:
    platform_version: str = "model-training-v1.0.0"
    feature_set_version: str = "churn-features-v1.0.0"
    preprocessing_version: str = "preprocessing-v1.0.0"
    features_dir: Path = field(default_factory=lambda: Path("datasets/features/churn_features_v1"))
    preprocessing_metadata_path: Path = field(
        default_factory=lambda: Path("datasets/processed/preprocessing_v1/preprocessing_metadata.json")
    )
    configs_dir: Path = field(default_factory=lambda: Path("configs/models"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    experiments_dir: Path = field(default_factory=lambda: Path("experiments"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    random_state: int = 42
    primary_metric: str = "pr_auc"
    target_column: str = "churn"
    model_configs: tuple[str, ...] = ("dummy", "logistic", "random_forest", "xgboost")

    @classmethod
    def from_project_root(cls, project_root: Path) -> "TrainingPlatformConfig":
        root = project_root.resolve()
        return cls(
            features_dir=root / "datasets/features/churn_features_v1",
            preprocessing_metadata_path=root
            / "datasets/processed/preprocessing_v1/preprocessing_metadata.json",
            configs_dir=root / "configs/models",
            models_dir=root / "models",
            experiments_dir=root / "experiments",
            reports_dir=root / "reports",
            plots_dir=root / "plots",
        )
