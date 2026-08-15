from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

FEATURE_SET_V1 = "churn-features-v1.0.0"
FEATURE_SET_V1_1 = "churn-features-v1.1.0"
MODEL_VERSION_V1_1 = "model-hardening-v1.1.0"
THRESHOLD_POLICY_V1_1 = "threshold-policy-v1.1.0"
CALIBRATION_POLICY_V1_1 = "calibration-policy-v1.1.0"

TOTAL_POSSIBLE_ADDONS = 6


@dataclass(frozen=True)
class HardeningConfig:
    platform_version: str = MODEL_VERSION_V1_1
    feature_set_v1_dir: Path = field(default_factory=lambda: Path("datasets/features/churn_features_v1"))
    feature_set_v1_1_dir: Path = field(
        default_factory=lambda: Path("datasets/features/churn_features_v1_1")
    )
    preprocessing_metadata_path: Path = field(
        default_factory=lambda: Path("datasets/processed/preprocessing_v1/preprocessing_metadata.json")
    )
    models_baseline_dir: Path = field(default_factory=lambda: Path("models/logistic"))
    models_v1_1_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.1"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    docs_dir: Path = field(default_factory=lambda: Path("docs/milestones"))
    random_state: int = 42
    target_column: str = "churn"
    id_column: str = "customer_id"
    cv_folds: int = 5

    @classmethod
    def from_project_root(cls, root: Path) -> "HardeningConfig":
        r = root.resolve()
        return cls(
            feature_set_v1_dir=r / "datasets/features/churn_features_v1",
            feature_set_v1_1_dir=r / "datasets/features/churn_features_v1_1",
            preprocessing_metadata_path=r
            / "datasets/processed/preprocessing_v1/preprocessing_metadata.json",
            models_baseline_dir=r / "models/logistic",
            models_v1_1_dir=r / "models/logistic-v1.1",
            reports_dir=r / "reports",
            plots_dir=r / "plots",
            docs_dir=r / "docs/milestones",
        )
