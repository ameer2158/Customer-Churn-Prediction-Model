from __future__ import annotations

from model_hardening.config import TOTAL_POSSIBLE_ADDONS

# Features removed in V1.1 (exact duplicate or redundant engineered mirror of OHE).
FEATURES_REMOVED_V1_1: list[dict[str, str]] = [
    {
        "old_feature": "historical_revenue_proxy",
        "reason": "exact_duplicate",
        "retained_replacement": "total_charges",
        "interpretability_effect": "Single revenue history signal; avoids double-counting in coefficients/SHAP.",
    },
    {
        "old_feature": "has_partner",
        "reason": "exact_duplicate",
        "retained_replacement": "partner_Yes",
        "interpretability_effect": "Use explicit OHE partner category.",
    },
    {
        "old_feature": "has_dependents",
        "reason": "exact_duplicate",
        "retained_replacement": "dependents_Yes",
        "interpretability_effect": "Use explicit OHE dependents category.",
    },
    {
        "old_feature": "is_fiber_customer",
        "reason": "exact_duplicate",
        "retained_replacement": "internet_service_Fiber optic",
        "interpretability_effect": "Fiber status read from internet service one-hot.",
    },
    {
        "old_feature": "is_month_to_month",
        "reason": "exact_duplicate",
        "retained_replacement": "contract_Month-to-month",
        "interpretability_effect": "Contract type via one-hot only.",
    },
    {
        "old_feature": "is_one_year_contract",
        "reason": "exact_duplicate",
        "retained_replacement": "contract_One year",
        "interpretability_effect": "Contract type via one-hot only.",
    },
    {
        "old_feature": "is_two_year_contract",
        "reason": "exact_duplicate",
        "retained_replacement": "contract_Two year",
        "interpretability_effect": "Contract type via one-hot only.",
    },
    {
        "old_feature": "is_long_term_contract",
        "reason": "exact_duplicate",
        "retained_replacement": "contract_Two year",
        "interpretability_effect": "Collapses duplicate two-year indicator.",
    },
    {
        "old_feature": "is_electronic_check",
        "reason": "exact_duplicate",
        "retained_replacement": "payment_method_Electronic check",
        "interpretability_effect": "Payment method via one-hot.",
    },
    {
        "old_feature": "risk_new_customer_high_charge",
        "reason": "exact_duplicate",
        "retained_replacement": "high_charge_new_customer",
        "interpretability_effect": "One interaction term for new + high charge.",
    },
    {
        "old_feature": "multiple_lines_No phone service",
        "reason": "exact_duplicate",
        "retained_replacement": "phone_service_No",
        "interpretability_effect": "Removes collinear phone/multiple-lines encoding.",
    },
]

REMOVED_FEATURE_NAMES = {x["old_feature"] for x in FEATURES_REMOVED_V1_1}


def fix_addon_adoption_ratio(frame):
    import pandas as pd

    out = frame.copy()
    if "addon_count" in out.columns:
        ratio = (out["addon_count"].astype(float) / float(TOTAL_POSSIBLE_ADDONS)).clip(0.0, 1.0)
        out["addon_adoption_ratio"] = ratio
    return out


def migrate_v1_frame_to_v1_1(frame):
    import pandas as pd

    fixed = fix_addon_adoption_ratio(frame)
    drop = [c for c in REMOVED_FEATURE_NAMES if c in fixed.columns]
    return fixed.drop(columns=drop)


def feature_family(name: str) -> str:
    if name.startswith("contract_") or "contract" in name:
        return "contract"
    if name.startswith("payment_") or "payment" in name or "electronic" in name.lower():
        return "payment"
    if "charge" in name or "billing" in name or name in {"tenure", "total_charges"}:
        return "billing"
    if "internet" in name or "fiber" in name or "addon" in name or "streaming" in name:
        return "services"
    if name.startswith("risk_") or "interaction" in name:
        return "interactions"
    if "partner" in name or "dependents" in name or "household" in name:
        return "stability"
    if "tenure" in name or "customer" in name or "lifecycle" in name or name == "tenure_log":
        return "lifecycle"
    if "revenue" in name or "proxy" in name:
        return "value_proxies"
    return "other"
