from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from feature_engineering_v1_3.billing_consistency import (
    build_billing_consistency_features,
    fit_billing_thresholds,
)
from feature_engineering_v1_3.config import (
    ALL_V13_FEATURES,
    FEATURE_FAMILIES,
    FeatureEngineeringV13Config,
    PASSTHROUGH_COLUMNS,
)
from feature_engineering_v1_3.fit_state import V13FitState
from feature_engineering_v1_3.interactions import build_interaction_features
from feature_engineering_v1_3.lifecycle import build_lifecycle_features
from feature_engineering_v1_3.relative_price import build_relative_price_features, fit_relative_price
from feature_engineering_v1_3.revenue_proxy import build_revenue_proxy_features
from feature_engineering_v1_3.service_adoption import build_service_adoption_features
from feature_engineering_v1_3.stability import build_stability_features
from feature_engineering_v1_3.utils import col_as_float, read_json
from feature_engineering_v1_3.value_mismatch import (
    build_value_mismatch_features,
    fit_value_mismatch_thresholds,
)


@dataclass
class ChurnFeatureTransformerV13:
    config: FeatureEngineeringV13Config
    fit_state: V13FitState | None = None
    v11_feature_names: list[str] = field(default_factory=list)
    v13_feature_names: list[str] = field(default_factory=list)
    feature_order: list[str] = field(default_factory=list)
    selected_v13_features: list[str] | None = None
    is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "ChurnFeatureTransformerV13":
        self._validate_v11_input(train_df)
        schema_path = self.config.input_features_dir / "feature_schema.json"
        if schema_path.exists():
            schema = read_json(schema_path)
            self.v11_feature_names = list(schema["model_feature_names"])
        else:
            passthrough = set(PASSTHROUGH_COLUMNS)
            self.v11_feature_names = [
                c for c in train_df.columns if c not in passthrough and c not in ALL_V13_FEATURES
            ]

        state = fit_relative_price(train_df)
        fit_billing_thresholds(train_df, state, self.config)

        service_feats = build_service_adoption_features(train_df)
        addon_ratio = service_feats["addon_adoption_ratio_available"]
        fit_value_mismatch_thresholds(train_df, state, self.config, addon_ratio)

        monthly = col_as_float(train_df, "monthly_charges")
        state.high_charge_threshold = float(
            monthly.quantile(self.config.high_charge_quantile)
        )
        state.sorted_train_monthly_charges = np.sort(monthly.to_numpy())

        risk_proxy = build_revenue_proxy_features(
            train_df,
            V13FitState(revenue_risk_threshold=0.0),
        )
        state.revenue_risk_threshold = float(
            risk_proxy["monthly_revenue_at_risk"].quantile(self.config.revenue_risk_quantile)
        )

        self.fit_state = state
        self.v13_feature_names = list(ALL_V13_FEATURES)
        fitted = self.transform(train_df)
        self.feature_order = list(fitted.columns)
        self.is_fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.fit_state is None:
            raise RuntimeError("Transformer must be fitted before transform.")
        self._validate_v11_input(frame)
        base = frame.copy()
        for col in self.v11_feature_names:
            if col not in base.columns:
                raise ValueError(f"Missing V1.1 column: {col}")

        state = self.fit_state
        monthly = col_as_float(base, "monthly_charges")
        high_charge = monthly >= state.high_charge_threshold

        parts = [
            build_lifecycle_features(base),
            build_relative_price_features(base, state),
            build_billing_consistency_features(base, state),
        ]
        service_feats = build_service_adoption_features(base)
        parts.append(service_feats)
        relative = parts[1]
        high_relative = relative["monthly_charge_relative_to_peer_group"] >= 1.0
        parts.append(build_interaction_features(base, high_charge, high_relative))
        parts.append(
            build_value_mismatch_features(
                base,
                state,
                service_feats["addon_adoption_ratio_available"],
                high_relative,
            )
        )
        parts.append(build_stability_features(base))
        parts.append(build_revenue_proxy_features(base, state))

        engineered = pd.concat(parts, axis=1)
        active_v13 = list(ALL_V13_FEATURES)
        for col in active_v13:
            if col not in engineered.columns:
                raise ValueError(f"Missing V1.3 feature: {col}")

        out = base.copy()
        for col in active_v13:
            out[col] = engineered[col].values
        if self.feature_order:
            missing = [c for c in self.feature_order if c not in out.columns]
            if missing:
                raise ValueError(f"Feature order mismatch; missing: {missing}")
            out = out.loc[:, self.feature_order]
        return out

    def transform_single_customer(self, row: pd.Series | dict) -> pd.Series:
        if isinstance(row, dict):
            frame = pd.DataFrame([row])
        else:
            frame = pd.DataFrame([row.to_dict()])
        return self.transform(frame).iloc[0]

    def get_model_feature_names(self) -> list[str]:
        if self.selected_v13_features is not None:
            return self.v11_feature_names + self.selected_v13_features
        return self.v11_feature_names + list(ALL_V13_FEATURES)

    def set_selected_features(self, features: list[str]) -> None:
        unknown = set(features) - set(ALL_V13_FEATURES)
        if unknown:
            raise ValueError(f"Unknown V1.3 features: {sorted(unknown)}")
        self.selected_v13_features = list(features)

    @staticmethod
    def family_features(family: str) -> list[str]:
        if family == "all_approved":
            return list(ALL_V13_FEATURES)
        if family not in FEATURE_FAMILIES:
            raise ValueError(f"Unknown family: {family}")
        return FEATURE_FAMILIES[family]

    @staticmethod
    def _validate_v11_input(frame: pd.DataFrame) -> None:
        required = {"tenure", "monthly_charges", "total_charges", "churn", "customer_id"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
