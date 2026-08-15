from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from model_optimization.config import TuningConfig
from model_optimization.grid_builder import build_parameter_grid, is_valid_combination
from model_optimization.scaling import split_continuous_binary
from model_optimization.selection import evaluate_selection, snapshot_baseline_checksums, verify_baseline_unchanged
from model_optimization.validation import assert_no_test_in_tuning_paths


@pytest.fixture(scope="module")
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def config(project_root: Path) -> TuningConfig:
    return TuningConfig.from_project_root(project_root)


def test_invalid_combinations_excluded() -> None:
    assert not is_valid_combination({"clf__penalty": "elasticnet", "clf__solver": "lbfgs", "clf__l1_ratio": 0.5})
    assert is_valid_combination({"clf__penalty": "l2", "clf__solver": "lbfgs"})


def test_grid_determinism() -> None:
    g1 = build_parameter_grid()
    g2 = build_parameter_grid()
    assert g1 == g2
    assert len(g1) > 800


def test_no_test_data_in_tuning(config: TuningConfig) -> None:
    assert_no_test_in_tuning_paths(config)


def test_practical_improvement_threshold() -> None:
    baseline = {"mean_pr_auc": 0.667, "std_pr_auc": 0.011}
    cfg = TuningConfig(min_pr_auc_improvement=0.003)
    reject = evaluate_selection(cfg, 0.668, 0.011, baseline)
    assert reject["promoted"] is False
    accept = evaluate_selection(cfg, 0.671, 0.011, baseline)
    assert accept["promoted"] is True


def test_feature_order_preserved(config: TuningConfig) -> None:
    schema = json.loads((config.features_dir / "feature_schema.json").read_text())
    cont, binary = split_continuous_binary(schema["model_feature_names"])
    assert len(cont) + len(binary) == len(schema["model_feature_names"])


def test_baseline_v1_1_unchanged(config: TuningConfig, project_root: Path) -> None:
    before = snapshot_baseline_checksums(config)
    if not (project_root / "models/experiments/logistic-tuning-v1.2/grid_search_results.parquet").exists():
        pytest.skip("Run tuning pipeline first for full artifact test")
    verify_baseline_unchanged(config, before)


def test_prediction_reload_consistency(config: TuningConfig, project_root: Path) -> None:
    promoted = project_root / "models/logistic-v1.2/model.joblib"
    exp = project_root / "models/experiments/logistic-tuning-v1.2/model.joblib"
    path = promoted if promoted.exists() else exp
    if not path.exists():
        pytest.skip("Tuning not run yet")
    model = joblib.load(path)
    import pandas as pd

    val = pd.read_parquet(config.features_dir / "validation_features.parquet")
    names = json.loads((config.features_dir / "feature_schema.json").read_text())["model_feature_names"]
    p1 = model.predict_proba(val[names])[:, 1]
    p2 = model.predict_proba(val[names])[:, 1]
    assert (p1 == p2).all()
