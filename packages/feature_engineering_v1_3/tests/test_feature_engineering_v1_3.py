from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from feature_engineering_v1_3.billing_consistency import build_billing_consistency_features, fit_billing_thresholds
from feature_engineering_v1_3.config import ALL_V13_FEATURES, FeatureEngineeringV13Config
from feature_engineering_v1_3.interactions import build_interaction_features
from feature_engineering_v1_3.lifecycle import build_lifecycle_features, tenure_stage_label
from feature_engineering_v1_3.relative_price import build_relative_price_features, fit_relative_price
from feature_engineering_v1_3.service_adoption import build_service_adoption_features
from feature_engineering_v1_3.transformer import ChurnFeatureTransformerV13
from feature_engineering_v1_3.utils import safe_divide
from feature_engineering_v1_3.validation import (
    snapshot_v11_checksums,
    snapshot_v12_checksums,
    verify_v11_columns_preserved,
    verify_v12_unchanged,
)


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def config() -> FeatureEngineeringV13Config:
    return FeatureEngineeringV13Config.from_project_root(ROOT)


@pytest.fixture(scope="module")
def train_df(config: FeatureEngineeringV13Config) -> pd.DataFrame:
    return pd.read_parquet(config.input_features_dir / "train_features.parquet")


def test_lifecycle_boundaries(train_df: pd.DataFrame) -> None:
    feats = build_lifecycle_features(train_df)
    tenure = train_df["tenure"].astype(float)
    assert feats.loc[tenure <= 3, "tenure_0_to_3"].eq(1).all()
    assert feats.loc[(tenure >= 4) & (tenure <= 6), "tenure_4_to_6"].eq(1).all()
    assert feats.loc[tenure > 12, "post_first_year_customer"].eq(1).all()


def test_tenure_stage_labels() -> None:
    tenure = pd.Series([0, 3, 4, 12, 13, 49, 60])
    labels = tenure_stage_label(tenure)
    assert labels.tolist() == [
        "tenure_0_to_3",
        "tenure_0_to_3",
        "tenure_4_to_6",
        "tenure_7_to_12",
        "tenure_13_to_24",
        "tenure_49_plus",
        "tenure_49_plus",
    ]


def test_group_stats_fitted_on_train_only(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    val = pd.read_parquet(config.input_features_dir / "validation_features.parquet")
    state = fit_relative_price(train_df)
    train_feats = build_relative_price_features(train_df, state)
    val_feats = build_relative_price_features(val, state)
    assert not train_feats.isna().any().any()
    assert not val_feats.isna().any().any()
    assert state.contract_stats.global_mean == pytest.approx(float(train_df["monthly_charges"].mean()))


def test_safe_divide_zero_denominator() -> None:
    num = pd.Series([1.0, 2.0])
    den = pd.Series([0.0, 2.0])
    out = safe_divide(num, den)
    assert out.tolist() == [0.0, 1.0]


def test_addon_ratios_bounded(train_df: pd.DataFrame) -> None:
    feats = build_service_adoption_features(train_df)
    ratio = feats["addon_adoption_ratio_available"]
    assert ratio.min() >= 0.0
    assert ratio.max() <= 1.0


def test_transformer_no_nan_inf(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    transformer = ChurnFeatureTransformerV13(config).fit(train_df)
    out = transformer.transform(train_df)
    numeric = out.select_dtypes(include=[np.number])
    assert not out.isna().any().any()
    assert not np.isinf(numeric.to_numpy()).any()
    for col in ALL_V13_FEATURES:
        assert col in out.columns


def test_transform_single_customer(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    transformer = ChurnFeatureTransformerV13(config).fit(train_df)
    row = train_df.iloc[0]
    single = transformer.transform_single_customer(row)
    batch = transformer.transform(train_df.iloc[[0]]).iloc[0]
    pd.testing.assert_series_equal(single, batch)


def test_v11_columns_preserved(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    transformer = ChurnFeatureTransformerV13(config).fit(train_df)
    out = transformer.transform(train_df)
    v11_schema = json.loads((config.input_features_dir / "feature_schema.json").read_text())
    for col in v11_schema["model_feature_names"]:
        assert (train_df[col].values == out[col].values).all()


def test_feature_order_stable(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    t1 = ChurnFeatureTransformerV13(config).fit(train_df)
    t2 = ChurnFeatureTransformerV13(config).fit(train_df)
    assert t1.feature_order == t2.feature_order


def test_v11_checksums_unchanged_after_export(config: FeatureEngineeringV13Config) -> None:
    before = snapshot_v11_checksums(config)
    from feature_engineering_v1_3.export import export_v13_features

    export_v13_features(config)
    verify_v11_columns_preserved(config)
    after = snapshot_v11_checksums(config)
    assert before == after


def test_billing_gap_safe_at_tenure_zero(train_df: pd.DataFrame, config: FeatureEngineeringV13Config) -> None:
    state = fit_relative_price(train_df)
    fit_billing_thresholds(train_df, state, config)
    zero_tenure = train_df[train_df["tenure"] == 0].head(5)
    if zero_tenure.empty:
        zero_tenure = train_df.head(1).copy()
        zero_tenure["tenure"] = 0
    feats = build_billing_consistency_features(zero_tenure, state)
    assert not feats.isna().any().any()
    assert not np.isinf(feats.select_dtypes(include=[np.number]).to_numpy()).any()


def test_interaction_features(train_df: pd.DataFrame) -> None:
    monthly = train_df["monthly_charges"].astype(float)
    high = monthly >= monthly.quantile(0.75)
    high_rel = pd.Series(True, index=train_df.index)
    feats = build_interaction_features(train_df, high, high_rel)
    assert set(feats.columns) == {
        "new_customer_electronic_check",
        "first_year_month_to_month",
        "loyal_customer_month_to_month",
        "month_to_month_without_autopay",
        "long_contract_with_autopay",
        "new_customer_without_autopay",
        "electronic_check_high_charge",
        "month_to_month_high_relative_charge",
    }
    assert feats.dtypes.apply(lambda d: d in (int, np.int64, bool)).all()


def test_no_target_in_model_features(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    transformer = ChurnFeatureTransformerV13(config).fit(train_df)
    names = transformer.get_model_feature_names()
    assert "churn" not in names
    assert "customer_id" not in names


def test_v12_artifacts_unchanged(config: FeatureEngineeringV13Config) -> None:
    before = snapshot_v12_checksums(config)
    from feature_engineering_v1_3.export import export_v13_features

    export_v13_features(config)
    verify_v12_unchanged(config, before)


def test_unseen_group_fallback(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    state = fit_relative_price(train_df)
    synthetic = train_df.iloc[[0]].copy()
    synthetic["contract_Month-to-month"] = 0
    synthetic["contract_One year"] = 0
    synthetic["contract_Two year"] = 0
    feats = build_relative_price_features(synthetic, state)
    assert feats["monthly_charge_vs_contract_mean"].iloc[0] == pytest.approx(
        synthetic["monthly_charges"].iloc[0] / state.contract_stats.global_mean
    )


def test_promotion_threshold_constant() -> None:
    from feature_engineering_v1_3.config import BASELINE_CV_PR_AUC, MIN_CV_PR_AUC_GAIN

    assert BASELINE_CV_PR_AUC == 0.6711
    assert MIN_CV_PR_AUC_GAIN == 0.002


def test_deterministic_rerun(config: FeatureEngineeringV13Config, train_df: pd.DataFrame) -> None:
    t1 = ChurnFeatureTransformerV13(config).fit(train_df)
    t2 = ChurnFeatureTransformerV13(config).fit(train_df)
    out1 = t1.transform(train_df)
    out2 = t2.transform(train_df)
    pd.testing.assert_frame_equal(out1, out2)


def test_promotion_decision_not_met(config: FeatureEngineeringV13Config) -> None:
    selection = json.loads((config.output_dir / "feature_selection_results.json").read_text())
    assert selection["promoted"] is False
    assert selection["accepted_features"] == []
    assert selection["final_cv_metrics"]["mean_pr_auc"] == pytest.approx(0.6711, abs=0.001)


def test_selection_csv_has_headers_when_no_features_accepted(config: FeatureEngineeringV13Config) -> None:
    from feature_engineering_v1_3.selection import write_selection_report_csv

    selection = json.loads((config.output_dir / "feature_selection_results.json").read_text())
    csv_path = config.reports_dir / "feature_selection_v1_3.csv"
    write_selection_report_csv(selection, csv_path)
    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == [
        "selection_level",
        "name",
        "mean_pr_auc",
        "gain_vs_baseline",
        "accepted",
        "threshold",
        "reason",
    ]
    assert len(frame) >= len(selection["family_decisions"])
    assert (frame["selection_level"] == "family").any()
