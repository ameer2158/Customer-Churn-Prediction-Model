from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE_SET_V1_1 = "churn-features-v1.1.0"
MODEL_VERSION_V1_2 = "logistic-tuning-v1.2.0"
MODEL_VERSION_V1_3_IMBALANCE = "logistic-imbalance-v1.3.0"

BASELINE_CV_PR_AUC = 0.6711061836371799
BASELINE_CV_STD_PR_AUC = 0.010010613268615909
MIN_CV_PR_AUC_GAIN = 0.002

FIXED_LOGISTIC_PARAMS = {
    "scale__scale_mode": "continuous",
    "clf__penalty": "elasticnet",
    "clf__C": 0.1,
    "clf__solver": "saga",
    "clf__l1_ratio": 0.75,
}

CLASS_WEIGHT_STRATEGIES: list[dict[str, Any] | str | None] = [
    None,
    "balanced",
    {0: 1, 1: 1.25},
    {0: 1, 1: 1.5},
    {0: 1, 1: 2.0},
    {0: 1, 1: 2.5},
    {0: 1, 1: 3.0},
    {0: 1, 1: 4.0},
]


def class_weight_label(class_weight: dict[str, Any] | str | None) -> str:
    if class_weight is None:
        return "none"
    if class_weight == "balanced":
        return "balanced"
    if isinstance(class_weight, dict):
        return f"pos_{class_weight[1]:g}"
    return str(class_weight)


@dataclass(frozen=True)
class ImbalanceConfig:
    platform_version: str = MODEL_VERSION_V1_3_IMBALANCE
    feature_set_version: str = FEATURE_SET_V1_1
    features_dir: Path = field(default_factory=lambda: Path("datasets/features/churn_features_v1_1"))
    baseline_model_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.2"))
    output_model_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.3-imbalance"))
    experiment_dir: Path = field(
        default_factory=lambda: Path("models/experiments/logistic-imbalance-v1.3")
    )
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    random_state: int = 42
    cv_folds: int = 5
    target_column: str = "churn"
    id_column: str = "customer_id"
    top_percent_policy: float = 0.20
    min_cv_pr_auc_gain: float = MIN_CV_PR_AUC_GAIN
    max_iter: int = 5000

    @classmethod
    def from_project_root(cls, root: Path) -> "ImbalanceConfig":
        r = root.resolve()
        return cls(
            features_dir=r / "datasets/features/churn_features_v1_1",
            baseline_model_dir=r / "models/logistic-v1.2",
            output_model_dir=r / "models/logistic-v1.3-imbalance",
            experiment_dir=r / "models/experiments/logistic-imbalance-v1.3",
            reports_dir=r / "reports",
            plots_dir=r / "plots",
        )
