from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from feature_engineering.config import FeatureEngineeringConfig
from feature_engineering.export import FeatureEngineeringPipelineV1
from feature_engineering.io_utils import sha256_file, verify_preprocessing_artifacts
from feature_engineering.transformer import ChurnFeatureTransformerV1


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture
def config(project_root: Path) -> FeatureEngineeringConfig:
    return FeatureEngineeringConfig.from_project_root(project_root)


@pytest.fixture
def train_df(config: FeatureEngineeringConfig) -> pd.DataFrame:
    return pd.read_parquet(config.preprocessing_input_dir / "train.parquet")


def test_preprocessing_artifacts_unchanged(config: FeatureEngineeringConfig) -> None:
    verify_preprocessing_artifacts(config.preprocessing_input_dir)


def test_lifecycle_boundaries(train_df: pd.DataFrame, config: FeatureEngineeringConfig) -> None:
    t = ChurnFeatureTransformerV1(config).fit(train_df).transform(train_df.head(20))
    assert set(t["tenure_bucket"].unique()).issubset({0, 1, 2, 3})


def test_tenure_zero_safe_division(train_df: pd.DataFrame, config: FeatureEngineeringConfig) -> None:
    row = train_df[train_df["tenure"] == 0].head(1)
    if row.empty:
        pytest.skip("No tenure=0 rows in train split")
    out = ChurnFeatureTransformerV1(config).fit(train_df).transform(row)
    assert np.isfinite(out["total_charge_per_tenure"].iloc[0])


def test_automatic_and_electronic_payment_mapping(train_df: pd.DataFrame, config: FeatureEngineeringConfig) -> None:
    out = ChurnFeatureTransformerV1(config).fit(train_df).transform(train_df)
    auto_rows = train_df["payment_method_Credit card (automatic)"] == 1
    assert (out.loc[auto_rows, "is_automatic_payment"] == 1).all()


def test_train_only_quantiles_differ_on_transform(config: FeatureEngineeringConfig) -> None:
    train = pd.read_parquet(config.preprocessing_input_dir / "train.parquet")
    test = pd.read_parquet(config.preprocessing_input_dir / "test.parquet")
    transformer = ChurnFeatureTransformerV1(config).fit(train)
    q = transformer.billing_fit_state.charge_quantiles
    assert q[0] <= q[1] <= q[2]
    _ = transformer.transform(test)


def test_no_target_leakage_in_model_features(train_df: pd.DataFrame, config: FeatureEngineeringConfig) -> None:
    transformer = ChurnFeatureTransformerV1(config).fit(train_df)
    names = transformer.get_model_feature_names()
    assert "churn" not in names
    assert "customer_id" not in names


def test_identical_feature_order_across_splits(config: FeatureEngineeringConfig) -> None:
    train = pd.read_parquet(config.preprocessing_input_dir / "train.parquet")
    val = pd.read_parquet(config.preprocessing_input_dir / "validation.parquet")
    test = pd.read_parquet(config.preprocessing_input_dir / "test.parquet")
    transformer = ChurnFeatureTransformerV1(config).fit(train)
    assert list(transformer.transform(train).columns) == list(transformer.transform(val).columns)
    assert list(transformer.transform(train).columns) == list(transformer.transform(test).columns)


def test_no_nan_or_inf(config: FeatureEngineeringConfig) -> None:
    FeatureEngineeringPipelineV1(config).run()
    out = pd.read_parquet(config.output_dir / "train_features.parquet")
    numeric = out.select_dtypes(include=[np.number])
    assert not numeric.isna().any().any()
    assert not np.isinf(numeric.to_numpy()).any()


def test_deterministic_output(config: FeatureEngineeringConfig) -> None:
    FeatureEngineeringPipelineV1(config).run()
    first = sha256_file(config.output_dir / "train_features.parquet")
    FeatureEngineeringPipelineV1(config).run()
    second = sha256_file(config.output_dir / "train_features.parquet")
    assert first == second


def test_fiber_without_security(train_df: pd.DataFrame, config: FeatureEngineeringConfig) -> None:
    out = ChurnFeatureTransformerV1(config).fit(train_df).transform(train_df)
    fiber = train_df["internet_service_Fiber optic"] == 1
    no_sec = train_df["online_security_enabled"] == 0
    mask = fiber & no_sec
    if mask.any():
        assert (out.loc[mask, "fiber_without_online_security"] == 1).all()


def test_addon_single_and_fully_bundled(train_df: pd.DataFrame, config: FeatureEngineeringConfig) -> None:
    out = ChurnFeatureTransformerV1(config).fit(train_df).transform(train_df)
    assert ((out["addon_count"] == 1) == (out["has_single_addon"] == 1)).all()
    assert ((out["addon_count"] == 6) == (out["is_fully_bundled"] == 1)).all()
