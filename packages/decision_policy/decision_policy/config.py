from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BusinessCostConfig:
    false_negative_cost: float = 5.0
    false_positive_cost: float = 1.0
    true_positive_benefit: float = 3.0
    true_negative_benefit: float = 0.0


@dataclass(frozen=True)
class ThresholdScanConfig:
    min_threshold: float = 0.05
    max_threshold: float = 0.95
    step: float = 0.01
    target_recall: float = 0.80


@dataclass(frozen=True)
class DecisionPolicyConfig:
    platform_version: str = "decision-policy-v1.0.0"
    threshold_policy_version: str = "threshold-policy-v1.0.0"
    calibration_policy_version: str = "calibration-policy-v1.0.0"
    risk_policy_version: str = "risk-policy-v1.0.0"
    selected_algorithm: str = "logistic"
    model_version: str = "model-training-v1.0.0"
    feature_set_version: str = "churn-features-v1.0.0"
    preprocessing_version: str = "preprocessing-v1.0.0"
    features_dir: Path = field(default_factory=lambda: Path("datasets/features/churn_features_v1"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    target_column: str = "churn"
    id_column: str = "customer_id"
    threshold_selection_method: str = "business_utility"
    business_costs: BusinessCostConfig = field(default_factory=BusinessCostConfig)
    threshold_scan: ThresholdScanConfig = field(default_factory=ThresholdScanConfig)
    discrimination_degradation_tolerance: float = 0.01

    @classmethod
    def from_project_root(cls, project_root: Path) -> "DecisionPolicyConfig":
        root = project_root.resolve()
        return cls(
            features_dir=root / "datasets/features/churn_features_v1",
            models_dir=root / "models",
            reports_dir=root / "reports",
            plots_dir=root / "plots",
        )

    @property
    def model_dir(self) -> Path:
        return self.models_dir / self.selected_algorithm
