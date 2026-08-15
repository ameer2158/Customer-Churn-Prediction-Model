from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

FEATURE_SET_V1_1 = "churn-features-v1.1.0"
FEATURE_SET_V1_3 = "churn-features-v1.3.0"
MODEL_VERSION_V1_2 = "logistic-tuning-v1.2.0"
MODEL_VERSION_V1_3 = "logistic-feature-engineering-v1.3.0"

BASELINE_CV_PR_AUC = 0.6711
MIN_CV_PR_AUC_GAIN = 0.002
CORRELATION_PRUNE_THRESHOLD = 0.95

# Fixed Logistic V1.2 hyperparameters (no retuning in this milestone).
FIXED_LOGISTIC_PARAMS = {
    "scale__scale_mode": "continuous",
    "clf__penalty": "elasticnet",
    "clf__C": 0.1,
    "clf__solver": "saga",
    "clf__class_weight": None,
    "clf__l1_ratio": 0.75,
}

CONTRACT_COLUMNS = (
    "contract_Month-to-month",
    "contract_One year",
    "contract_Two year",
)
INTERNET_SERVICE_COLUMNS = (
    "internet_service_DSL",
    "internet_service_Fiber optic",
    "internet_service_No",
)
ADDON_COLUMNS = (
    "online_security_enabled",
    "online_backup_enabled",
    "device_protection_enabled",
    "tech_support_enabled",
    "streaming_tv_enabled",
    "streaming_movies_enabled",
)
ESSENTIAL_ADDON_COLUMNS = ("online_security_enabled", "tech_support_enabled")
PREMIUM_ADDON_COLUMNS = (
    "online_backup_enabled",
    "device_protection_enabled",
    "streaming_tv_enabled",
    "streaming_movies_enabled",
)

LIFECYCLE_V13_FEATURES = [
    "tenure_0_to_3",
    "tenure_4_to_6",
    "tenure_7_to_12",
    "tenure_13_to_24",
    "tenure_25_to_48",
    "tenure_49_plus",
    "tenure_months_log1p",
    "first_quarter_customer",
    "first_year_customer",
    "post_first_year_customer",
]

RELATIVE_PRICE_V13_FEATURES = [
    "monthly_charge_vs_contract_mean",
    "monthly_charge_vs_contract_median",
    "monthly_charge_vs_internet_service_mean",
    "monthly_charge_vs_internet_service_median",
    "monthly_charge_vs_tenure_stage_mean",
    "monthly_charge_relative_to_peer_group",
    "is_expensive_within_contract",
    "is_expensive_within_internet_type",
]

BILLING_V13_FEATURES = [
    "expected_total_charges_proxy",
    "total_charge_gap",
    "total_charge_gap_abs",
    "total_charge_gap_ratio",
    "billing_consistency_score",
    "unusually_low_total_for_tenure",
    "unusually_high_total_for_tenure",
]

INTERACTIONS_V13_FEATURES = [
    "new_customer_electronic_check",
    "first_year_month_to_month",
    "loyal_customer_month_to_month",
    "month_to_month_without_autopay",
    "long_contract_with_autopay",
    "new_customer_without_autopay",
    "electronic_check_high_charge",
    "month_to_month_high_relative_charge",
]

SERVICE_V13_FEATURES = [
    "addon_count_available_services",
    "addon_adoption_ratio_available",
    "essential_addon_count",
    "premium_addon_count",
    "security_support_bundle",
    "entertainment_bundle",
    "no_security_and_no_support",
    "partial_bundle_customer",
    "deeply_bundled_customer",
    "internet_service_without_any_addon",
]

VALUE_MISMATCH_V13_FEATURES = [
    "high_price_low_addon_adoption",
    "high_price_no_security_support",
    "fiber_low_bundle_depth",
    "expensive_month_to_month",
    "premium_service_low_commitment",
    "high_price_early_lifecycle",
    "high_charge_without_autopay",
]

STABILITY_V13_FEATURES = [
    "no_partner_month_to_month",
    "no_dependents_month_to_month",
    "low_household_stability_new_customer",
    "household_stability_long_contract",
    "low_commitment_score",
    "high_commitment_score",
    "commitment_autopay_interaction",
]

REVENUE_V13_FEATURES = [
    "monthly_revenue_at_risk",
    "annualized_revenue_proxy",
    "high_risk_high_revenue_customer",
    "revenue_priority_score",
]

ALL_V13_FEATURES = (
    LIFECYCLE_V13_FEATURES
    + RELATIVE_PRICE_V13_FEATURES
    + BILLING_V13_FEATURES
    + INTERACTIONS_V13_FEATURES
    + SERVICE_V13_FEATURES
    + VALUE_MISMATCH_V13_FEATURES
    + STABILITY_V13_FEATURES
    + REVENUE_V13_FEATURES
)

FEATURE_FAMILIES: dict[str, list[str]] = {
    "baseline_v11": [],
    "lifecycle": LIFECYCLE_V13_FEATURES,
    "relative_price": RELATIVE_PRICE_V13_FEATURES,
    "billing": BILLING_V13_FEATURES,
    "service": SERVICE_V13_FEATURES,
    "interactions": INTERACTIONS_V13_FEATURES,
    "value_mismatch": VALUE_MISMATCH_V13_FEATURES,
    "stability": STABILITY_V13_FEATURES,
    "revenue": REVENUE_V13_FEATURES,
}

CONTINUOUS_V13_FEATURES = frozenset(
    {
        "tenure_months_log1p",
        "monthly_charge_vs_contract_mean",
        "monthly_charge_vs_contract_median",
        "monthly_charge_vs_internet_service_mean",
        "monthly_charge_vs_internet_service_median",
        "monthly_charge_vs_tenure_stage_mean",
        "monthly_charge_relative_to_peer_group",
        "expected_total_charges_proxy",
        "total_charge_gap",
        "total_charge_gap_abs",
        "total_charge_gap_ratio",
        "billing_consistency_score",
        "addon_count_available_services",
        "addon_adoption_ratio_available",
        "essential_addon_count",
        "premium_addon_count",
        "monthly_revenue_at_risk",
        "annualized_revenue_proxy",
        "revenue_priority_score",
    }
)

PASSTHROUGH_COLUMNS = ("customer_id", "churn", "gender", "senior_citizen")


@dataclass(frozen=True)
class FeatureEngineeringV13Config:
    feature_set_version: str = FEATURE_SET_V1_3
    input_features_dir: Path = field(
        default_factory=lambda: Path("datasets/features/churn_features_v1_1")
    )
    output_dir: Path = field(
        default_factory=lambda: Path("datasets/features/churn_features_v1_3")
    )
    baseline_model_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.2"))
    promoted_model_dir: Path = field(default_factory=lambda: Path("models/logistic-v1.3"))
    experiment_dir: Path = field(
        default_factory=lambda: Path("models/experiments/logistic-feature-engineering-v1.3")
    )
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    plots_dir: Path = field(default_factory=lambda: Path("plots"))
    random_state: int = 42
    cv_folds: int = 5
    target_column: str = "churn"
    id_column: str = "customer_id"
    high_charge_quantile: float = 0.75
    low_addon_ratio_quantile: float = 0.25
    revenue_risk_quantile: float = 0.75
    billing_gap_low_quantile: float = 0.05
    billing_gap_high_quantile: float = 0.95
    max_iter: int = 5000
    top_percent_policy: float = 0.20

    @classmethod
    def from_project_root(cls, root: Path) -> "FeatureEngineeringV13Config":
        r = root.resolve()
        return cls(
            input_features_dir=r / "datasets/features/churn_features_v1_1",
            output_dir=r / "datasets/features/churn_features_v1_3",
            baseline_model_dir=r / "models/logistic-v1.2",
            promoted_model_dir=r / "models/logistic-v1.3",
            experiment_dir=r / "models/experiments/logistic-feature-engineering-v1.3",
            reports_dir=r / "reports",
            plots_dir=r / "plots",
        )
