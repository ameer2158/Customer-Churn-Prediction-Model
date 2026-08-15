from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from preprocessing.config import PreprocessingConfig
from preprocessing.features import get_model_feature_matrix
from preprocessing.io_utils import sha256_file, verify_raw_checksum
from preprocessing.pipeline import PreprocessingPipelineV1
from preprocessing.transforms import (
    TotalChargesPolicyViolation,
    apply_core_preprocessing,
    convert_total_charges,
    normalize_column_names,
)


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture
def config(project_root: Path) -> PreprocessingConfig:
    return PreprocessingConfig.from_project_root(project_root)


def test_raw_checksum_verification(config: PreprocessingConfig) -> None:
    checksum = verify_raw_checksum(config.raw_csv_path, config.raw_metadata_path)
    metadata = json.loads(config.raw_metadata_path.read_text())
    assert checksum == metadata["integrity"]["checksum"]


def test_total_charges_policy_violation() -> None:
    frame = pd.DataFrame(
        {
            "total_charges": ["", "10.0"],
            "tenure": [1, 12],
        }
    )
    with pytest.raises(TotalChargesPolicyViolation):
        convert_total_charges(frame)


def test_service_flags_semantics() -> None:
    raw = pd.read_csv(Path(__file__).resolve().parents[3] / "datasets/raw/ibm_telco/Telco-Customer-Churn.csv")
    cleaned = apply_core_preprocessing(raw)
    no_internet = cleaned[cleaned["internet_service"] == "No"]
    assert (no_internet["has_internet_service"] == 0).all()
    assert (no_internet["online_security_enabled"] == 0).all()


def test_customer_id_excluded_from_model_features(config: PreprocessingConfig, project_root: Path) -> None:
    PreprocessingPipelineV1(config).run()
    schema = json.loads((config.output_dir / "feature_schema.json").read_text())
    names = schema["model_feature_names"]
    matrix = get_model_feature_matrix(
        pd.read_parquet(config.output_dir / "train.parquet"),
        names,
        config,
    )
    assert config.id_column not in matrix.columns
    assert config.target_column not in matrix.columns
    assert "gender" not in matrix.columns
    assert "senior_citizen" not in matrix.columns


def test_split_no_overlap(config: PreprocessingConfig) -> None:
    result = PreprocessingPipelineV1(config).run()
    manifest = result.split_manifest
    train = set(manifest["train_customer_ids"])
    val = set(manifest["validation_customer_ids"])
    test = set(manifest["test_customer_ids"])
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert len(train) + len(val) + len(test) == result.metadata["output_rows"]


def test_deterministic_artifacts(config: PreprocessingConfig) -> None:
    PreprocessingPipelineV1(config).run()
    first = sha256_file(config.output_dir / "train.parquet")
    PreprocessingPipelineV1(config).run()
    second = sha256_file(config.output_dir / "train.parquet")
    assert first == second


def test_raw_unchanged_after_pipeline(config: PreprocessingConfig) -> None:
    before = sha256_file(config.raw_csv_path)
    PreprocessingPipelineV1(config).run()
    after = sha256_file(config.raw_csv_path)
    assert before == after


def test_scale_pos_weight_from_train_only(config: PreprocessingConfig) -> None:
    result = PreprocessingPipelineV1(config).run()
    train = pd.read_parquet(config.output_dir / "train.parquet")
    positives = (train["churn"] == 1).sum()
    negatives = (train["churn"] == 0).sum()
    expected = negatives / positives
    assert result.metadata["scale_pos_weight"] == pytest.approx(round(expected, 6), rel=0, abs=1e-6)
