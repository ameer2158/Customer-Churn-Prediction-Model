from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from feature_engineering.billing import BillingFitState, build_billing_features, fit_billing
from feature_engineering.config import FeatureEngineeringConfig
from feature_engineering.contract import build_contract_features
from feature_engineering.interactions import build_high_risk_interactions, build_internet_risk_features
from feature_engineering.lifecycle import build_lifecycle_features
from feature_engineering.payment import build_payment_features
from feature_engineering.schema import ENGINEERED_FEATURE_NAMES, PASSTHROUGH_COLUMNS
from feature_engineering.services import build_service_features
from feature_engineering.stability import build_stability_features
from feature_engineering.value_proxies import build_value_proxy_features
from feature_engineering._utils import col_as_float


@dataclass
class ChurnFeatureTransformerV1:
    config: FeatureEngineeringConfig
    billing_fit_state: BillingFitState | None = None
    sorted_train_monthly_charges: np.ndarray | None = None
    preprocessing_feature_names: list[str] = field(default_factory=list)
    feature_order: list[str] = field(default_factory=list)
    is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "ChurnFeatureTransformerV1":
        self._validate_input(train_df)
        passthrough = set(PASSTHROUGH_COLUMNS)
        self.preprocessing_feature_names = [
            c for c in train_df.columns if c not in passthrough
        ]
        self.billing_fit_state = fit_billing(train_df, self.config.high_charge_quantile)
        charges = col_as_float(train_df, "monthly_charges").to_numpy()
        self.sorted_train_monthly_charges = np.sort(charges)
        fitted = self.transform(train_df)
        self.feature_order = list(fitted.columns)
        self.is_fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.billing_fit_state is None or self.sorted_train_monthly_charges is None:
            raise RuntimeError("Transformer must be fitted before transform.")
        self._validate_input(frame)
        base = frame.copy()
        engineered_parts = [
            build_lifecycle_features(base, self.config),
            build_contract_features(base),
            build_payment_features(base),
            build_billing_features(
                base, self.billing_fit_state, self.sorted_train_monthly_charges
            ),
            build_service_features(base),
            build_internet_risk_features(base),
        ]
        billing = engineered_parts[3]
        high_charge = col_as_float(base, "monthly_charges") >= self.billing_fit_state.high_charge_threshold
        engineered_parts.append(build_high_risk_interactions(base, high_charge))
        engineered_parts.extend(
            [
                build_stability_features(base),
                build_value_proxy_features(base),
            ]
        )
        engineered = pd.concat(engineered_parts, axis=1)
        for col in ENGINEERED_FEATURE_NAMES:
            if col not in engineered.columns:
                raise ValueError(f"Missing engineered feature: {col}")
        out = pd.concat([base, engineered[ENGINEERED_FEATURE_NAMES]], axis=1)
        if self.feature_order:
            out = out.loc[:, self.feature_order]
        return out

    def get_model_feature_names(self) -> list[str]:
        return self.preprocessing_feature_names + ENGINEERED_FEATURE_NAMES

    @staticmethod
    def _validate_input(frame: pd.DataFrame) -> None:
        required = {"tenure", "monthly_charges", "total_charges", "churn", "customer_id"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
