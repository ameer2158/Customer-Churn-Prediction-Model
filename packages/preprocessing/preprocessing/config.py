from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PreprocessingConfig:
    """Frozen configuration for Preprocessing Pipeline V1."""

    project_root: Path
    raw_csv_path: Path
    raw_metadata_path: Path
    output_dir: Path = field(
        default_factory=lambda: Path("datasets/processed/preprocessing_v1")
    )
    preprocessing_version: str = "preprocessing-v1.0.0"
    random_state: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    id_column: str = "customer_id"
    target_column: str = "churn"
    raw_target_column: str = "Churn"
    excluded_model_columns: tuple[str, ...] = (
        "customer_id",
        "churn",
        "gender",
        "senior_citizen",
    )
    fairness_columns: tuple[str, ...] = ("gender", "senior_citizen")
    metrics_primary: tuple[str, ...] = (
        "roc_auc",
        "pr_auc",
        "recall",
        "precision",
        "f1",
    )
    metrics_secondary: tuple[str, ...] = (
        "accuracy",
        "log_loss",
        "brier_score",
        "confusion_matrix",
    )

    @classmethod
    def from_project_root(cls, project_root: Path) -> "PreprocessingConfig":
        root = project_root.resolve()
        raw_dir = root / "datasets/raw/ibm_telco"
        metadata_path = raw_dir / "metadata.json"
        return cls(
            project_root=root,
            raw_csv_path=raw_dir / "Telco-Customer-Churn.csv",
            raw_metadata_path=metadata_path,
            output_dir=root / "datasets/processed/preprocessing_v1",
        )

    def validate_ratios(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")
