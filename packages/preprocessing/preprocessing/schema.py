from __future__ import annotations

RAW_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

COLUMN_RENAME_MAP = {
    "customerID": "customer_id",
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": "churn_raw",
}

ADDON_COLUMNS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

SERVICE_FLAG_COLUMNS = [
    "has_internet_service",
    "online_security_enabled",
    "online_backup_enabled",
    "device_protection_enabled",
    "tech_support_enabled",
    "streaming_tv_enabled",
    "streaming_movies_enabled",
]

CATEGORICAL_FOR_ENCODER = [
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "contract",
    "paperless_billing",
    "payment_method",
]

NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "total_charges_was_missing",
    *SERVICE_FLAG_COLUMNS,
]
