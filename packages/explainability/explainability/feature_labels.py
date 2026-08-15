from __future__ import annotations

import re

READABLE_LABELS: dict[str, str] = {
    "is_new_customer": "Customer is in the first six months of tenure",
    "is_early_stage_customer": "Customer is in early lifecycle stage",
    "is_established_customer": "Customer is an established tenure cohort",
    "is_loyal_customer": "Customer is in loyal/long tenure cohort",
    "is_month_to_month": "Month-to-month contract (model association)",
    "is_electronic_check": "Electronic check payment method (model association)",
    "fiber_without_tech_support": "Fiber customer without tech support add-on",
    "fiber_without_online_security": "Fiber customer without online security add-on",
    "risk_new_customer_month_to_month": "Combined new-customer and month-to-month pattern",
    "risk_fiber_m2m_electronic_check": "Fiber + month-to-month + electronic check pattern",
}


def feature_family(name: str) -> str:
    if name.startswith("contract_") or name.startswith("is_") and "contract" in name:
        return "contract"
    if name.startswith("payment_method_") or "payment" in name or "electronic_check" in name:
        return "payment"
    if name.startswith("internet_service_") or "fiber" in name or "internet" in name:
        return "internet_services"
    if name.startswith("partner_") or name.startswith("dependents_") or "household" in name:
        return "household"
    if name.startswith("risk_"):
        return "risk_interactions"
    if "tenure" in name or "lifecycle" in name or "customer" in name:
        return "lifecycle"
    if "charge" in name or "billing" in name:
        return "billing"
    if "addon" in name or "security" in name or "support" in name or "streaming" in name:
        return "addons"
    return "other"


def readable_label(feature_name: str) -> str:
    if feature_name in READABLE_LABELS:
        return READABLE_LABELS[feature_name]
    if "_" in feature_name:
        parts = feature_name.split("_", 1)
        if len(parts) == 2 and parts[0] in {
            "contract",
            "payment_method",
            "internet_service",
            "partner",
            "dependents",
            "phone_service",
            "multiple_lines",
            "paperless_billing",
        }:
            category = parts[0].replace("_", " ")
            value = parts[1].replace("_", " ")
            return f"{category}: {value} (one-hot indicator)"
    return feature_name.replace("_", " ")


def association_phrase(direction: str, feature: str) -> str:
    label = readable_label(feature)
    if direction == "increases_risk":
        return f"This feature increased the model's estimated churn risk ({label})."
    return f"This feature decreased the model's estimated churn risk ({label})."
