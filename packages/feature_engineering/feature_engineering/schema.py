from __future__ import annotations

ADDON_ENABLED_COLUMNS = [
    "online_security_enabled",
    "online_backup_enabled",
    "device_protection_enabled",
    "tech_support_enabled",
    "streaming_tv_enabled",
    "streaming_movies_enabled",
]

ENGINEERED_FEATURE_NAMES = [
    # lifecycle
    "is_new_customer",
    "is_early_stage_customer",
    "is_established_customer",
    "is_loyal_customer",
    "tenure_bucket",
    "tenure_log",
    # contract
    "is_month_to_month",
    "is_one_year_contract",
    "is_two_year_contract",
    "is_long_term_contract",
    "contract_commitment_score",
    # payment
    "is_automatic_payment",
    "is_electronic_check",
    "payment_friction_score",
    # billing
    "monthly_charge_bucket",
    "monthly_charge_percentile",
    "total_charge_per_tenure",
    "high_charge_new_customer",
    "high_charge_month_to_month",
    "monthly_charge_to_total_charge_ratio",
    # services
    "addon_count",
    "addon_adoption_ratio",
    "has_no_addons",
    "has_single_addon",
    "has_many_addons",
    "is_fully_bundled",
    "missing_security_support_count",
    # internet/support risk
    "is_fiber_customer",
    "fiber_without_online_security",
    "fiber_without_tech_support",
    "fiber_without_security_or_support",
    "internet_without_security",
    "internet_without_tech_support",
    # interactions
    "risk_m2m_electronic_check",
    "risk_new_customer_month_to_month",
    "risk_new_customer_high_charge",
    "risk_fiber_m2m",
    "risk_fiber_m2m_electronic_check",
    "risk_high_charge_without_support",
    # stability
    "has_partner",
    "has_dependents",
    "household_stability_score",
    "no_partner_no_dependents",
    # value proxies
    "historical_revenue_proxy",
    "monthly_revenue_at_risk_proxy",
    "tenure_charge_interaction",
]

PASSTHROUGH_COLUMNS = ["customer_id", "churn", "gender", "senior_citizen"]
