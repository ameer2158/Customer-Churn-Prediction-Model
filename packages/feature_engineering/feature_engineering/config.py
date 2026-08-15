from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    feature_set_version: str = "churn-features-v1.0.0"
    preprocessing_version: str = "preprocessing-v1.0.0"
    preprocessing_input_dir: Path = field(
        default_factory=lambda: Path("datasets/processed/preprocessing_v1")
    )
    output_dir: Path = field(
        default_factory=lambda: Path("datasets/features/churn_features_v1")
    )
    random_state: int = 42
    id_column: str = "customer_id"
    target_column: str = "churn"
    fairness_columns: tuple[str, ...] = ("gender", "senior_citizen")
    excluded_model_columns: tuple[str, ...] = (
        "customer_id",
        "churn",
        "gender",
        "senior_citizen",
    )
    # Lifecycle thresholds (EDA-based, configurable)
    tenure_new_max: int = 6
    tenure_early_max: int = 12
    tenure_loyal_min: int = 49
    addon_many_min: int = 3
    high_charge_quantile: float = 0.75

    @classmethod
    def from_project_root(cls, project_root: Path) -> "FeatureEngineeringConfig":
        root = project_root.resolve()
        return cls(
            preprocessing_input_dir=root / "datasets/processed/preprocessing_v1",
            output_dir=root / "datasets/features/churn_features_v1",
        )
