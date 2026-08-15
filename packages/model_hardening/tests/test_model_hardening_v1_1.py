from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from model_hardening.config import TOTAL_POSSIBLE_ADDONS, HardeningConfig
from model_hardening.features_v1_1 import REMOVED_FEATURE_NAMES
from model_hardening.inference_contract import (
    build_inference_contract_v1_1,
    snapshot_baseline_model_checksums,
    validate_inference_contract,
    verify_baseline_unchanged,
)
from model_hardening.audit import export_feature_set_v1_1
from model_hardening.pipeline import run_model_hardening_v1_1


@pytest.fixture(scope="module")
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def config(project_root: Path) -> HardeningConfig:
    return HardeningConfig.from_project_root(project_root)


@pytest.fixture(scope="module")
def hardened(project_root: Path):
    return run_model_hardening_v1_1(project_root)


def test_addon_adoption_ratio_range(config: HardeningConfig) -> None:
    export_feature_set_v1_1(config)
    import pandas as pd

    train = pd.read_parquet(config.feature_set_v1_1_dir / "train_features.parquet")
    r = train["addon_adoption_ratio"]
    assert r.min() >= 0.0 and r.max() <= 1.0
    assert np.allclose(r, train["addon_count"] / TOTAL_POSSIBLE_ADDONS, atol=1e-6)


def test_feature_migration_mapping(config: HardeningConfig) -> None:
    export_feature_set_v1_1(config)
    mig = json.loads((config.feature_set_v1_1_dir / "feature_migration_v1_to_v1_1.json").read_text())
    assert mig["to_version"] == "churn-features-v1.1.0"
    assert len(mig["removed_features"]) == len(REMOVED_FEATURE_NAMES)


def test_feature_order_persistence(config: HardeningConfig) -> None:
    export_feature_set_v1_1(config)
    schema = json.loads((config.feature_set_v1_1_dir / "feature_schema.json").read_text())
    names = schema["model_feature_names"]
    import pandas as pd

    for split in ("train_features.parquet", "validation_features.parquet"):
        cols = [
            c
            for c in pd.read_parquet(config.feature_set_v1_1_dir / split).columns
            if c not in {"customer_id", "churn", "gender", "senior_citizen"}
        ]
        assert cols == names


def test_inference_contract_completeness() -> None:
    contract = build_inference_contract_v1_1(
        HardeningConfig(),
        ["a", "b"],
        "native",
        "threshold-policy-v1.1.0",
        "risk-policy-v1.1.0",
        {},
    )
    validate_inference_contract(contract)
    assert contract["positive_class"] == 1


def test_v1_baseline_unchanged_after_feature_export(config: HardeningConfig) -> None:
    before = snapshot_baseline_model_checksums(config)
    export_feature_set_v1_1(config)
    verify_baseline_unchanged(config, before)


def test_v1_1_artifacts_created(config: HardeningConfig, hardened: dict) -> None:
    d = config.models_v1_1_dir
    assert (d / "model.joblib").exists()
    contract = json.loads((d / "inference_contract.json").read_text())
    assert contract["positive_class"] == 1
    assert len(contract["ordered_feature_columns"]) == 67
    assert hardened["metrics"]["validation"]["pr_auc"] > 0.5


def test_explanation_reconstruction(config: HardeningConfig, hardened: dict) -> None:
    path = config.reports_dir / "customer_explanations_v1_1" / "true_positive.json"
    payload = json.loads(path.read_text())
    assert payload["consistency"]["probability_delta"] < 0.05
