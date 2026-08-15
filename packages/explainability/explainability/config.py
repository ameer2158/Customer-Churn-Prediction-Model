from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


SENSITIVE_FEATURES = frozenset({"gender", "senior_citizen"})


@dataclass(frozen=True)
class ExplainabilityConfig:
    version: str = "explainability-v1.0.0"
    selected_algorithm: str = "logistic"
    model_version: str = "model-training-v1.0.0"
    feature_set_version: str = "churn-features-v1.0.0"
    features_dir: Path = field(default_factory=lambda: Path("datasets/features/churn_features_v1"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    top_k: int = 5
    explanation_method_primary: str = "shap_linear"
    explanation_method_fallback: str = "coefficient_contribution"

    @classmethod
    def from_project_root(cls, project_root: Path) -> "ExplainabilityConfig":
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

    @property
    def customer_explanations_dir(self) -> Path:
        return self.reports_dir / "customer_explanations"
