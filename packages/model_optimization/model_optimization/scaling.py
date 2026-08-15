from __future__ import annotations

# Continuous numeric features for partial scaling (variant B).
CONTINUOUS_FEATURES = frozenset(
    {
        "tenure",
        "monthly_charges",
        "total_charges",
        "total_charges_was_missing",
        "tenure_bucket",
        "tenure_log",
        "contract_commitment_score",
        "payment_friction_score",
        "monthly_charge_bucket",
        "monthly_charge_percentile",
        "total_charge_per_tenure",
        "monthly_charge_to_total_charge_ratio",
        "addon_count",
        "addon_adoption_ratio",
        "missing_security_support_count",
        "household_stability_score",
        "monthly_revenue_at_risk_proxy",
        "tenure_charge_interaction",
    }
)

OHE_PREFIXES = (
    "partner_",
    "dependents_",
    "phone_service_",
    "multiple_lines_",
    "internet_service_",
    "contract_",
    "paperless_billing_",
    "payment_method_",
)


def split_continuous_binary(feature_names: list[str]) -> tuple[list[str], list[str]]:
    continuous = [f for f in feature_names if f in CONTINUOUS_FEATURES]
    binary = [f for f in feature_names if f not in CONTINUOUS_FEATURES]
    return continuous, binary
