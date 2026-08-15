from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

FEATURE_SET_V1_1 = "churn-features-v1.1.0"
MODEL_VERSION_V1_2 = "logistic-tuning-v1.2.0"
MIN_PR_AUC_IMPROVEMENT = 0.003


@dataclass(frozen=True)
class TuningConfig:
    platform_version: str = MODEL_VERSION_V1_2
    feature_set_version: str = FEATURE_SET_V1_1
    features_dir: Path = field(default_factory=lambda: Path("datasets/features/churn_features_v1_1"))
    baseline_model_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.1"))
    promoted_model_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.2"))
    experiment_dir: Path = field(default_factory=lambda: Path("models/experiments/logistic-tuning-v1.2"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    random_state: int = 42
    cv_folds: int = 5
    target_column: str = "churn"
    id_column: str = "customer_id"
    min_pr_auc_improvement: float = MIN_PR_AUC_IMPROVEMENT
    top_percent_policy: float = 0.20
    max_iter: int = 5000
    n_jobs: int = -1

    @classmethod
    def from_project_root(cls, root: Path) -> "TuningConfig":
        r = root.resolve()
        return cls(
            features_dir=r / "datasets/features/churn_features_v1_1",
            baseline_model_dir=r / "models/logistic-v1.1",
            promoted_model_dir=r / "models/logistic-v1.2",
            experiment_dir=r / "models/experiments/logistic-tuning-v1.2",
            reports_dir=r / "reports",
            plots_dir=r / "plots",
        )
