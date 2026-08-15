from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_optimization.imbalance_config import (
    BASELINE_CV_PR_AUC,
    CLASS_WEIGHT_STRATEGIES,
    FIXED_LOGISTIC_PARAMS,
    ImbalanceConfig,
    class_weight_label,
)
from model_optimization.imbalance_selection import snapshot_v12_checksums, verify_v12_unchanged


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def config() -> ImbalanceConfig:
    return ImbalanceConfig.from_project_root(ROOT)


def test_class_weight_strategies_count() -> None:
    assert len(CLASS_WEIGHT_STRATEGIES) == 8
    assert CLASS_WEIGHT_STRATEGIES[0] is None
    assert CLASS_WEIGHT_STRATEGIES[1] == "balanced"


def test_class_weight_labels() -> None:
    assert class_weight_label(None) == "none"
    assert class_weight_label("balanced") == "balanced"
    assert class_weight_label({0: 1, 1: 2.0}) == "pos_2"


def test_fixed_params_exclude_class_weight() -> None:
    assert "clf__class_weight" not in FIXED_LOGISTIC_PARAMS
    assert FIXED_LOGISTIC_PARAMS["clf__C"] == 0.1
    assert FIXED_LOGISTIC_PARAMS["clf__l1_ratio"] == 0.75


def test_v12_artifacts_unchanged(config: ImbalanceConfig) -> None:
    before = snapshot_v12_checksums(config)
    after = snapshot_v12_checksums(config)
    verify_v12_unchanged(config, before)
    assert before == after


def test_baseline_cv_constant() -> None:
    assert BASELINE_CV_PR_AUC == pytest.approx(0.6711, abs=0.0001)


def test_imbalance_report_exists_after_run(config: ImbalanceConfig) -> None:
    report_path = config.reports_dir / "imbalance_optimization_v1_3.json"
    if not report_path.exists():
        pytest.skip("Imbalance optimization not run yet")
    report = json.loads(report_path.read_text())
    assert report["strategies_evaluated"] == 8
    assert "selection" in report
    assert "comparison" in report
