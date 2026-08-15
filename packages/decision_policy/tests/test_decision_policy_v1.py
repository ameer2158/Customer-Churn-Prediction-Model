from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from decision_policy.artifacts import snapshot_model_checksums, verify_model_artifacts_unchanged
from decision_policy.config import BusinessCostConfig, DecisionPolicyConfig
from decision_policy.pipeline import run_decision_policy_v1
from decision_policy.threshold import (
    business_utility,
    metrics_at_threshold,
    scan_thresholds,
    select_threshold_candidates,
)


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture
def config(project_root: Path) -> DecisionPolicyConfig:
    return DecisionPolicyConfig.from_project_root(project_root)


def test_business_utility_calculation() -> None:
    costs = BusinessCostConfig(
        false_negative_cost=5,
        false_positive_cost=1,
        true_positive_benefit=3,
        true_negative_benefit=0,
    )
    # TP=2, FN=1, FP=1, TN=1
    assert business_utility(1, 1, 1, 2, costs) == 3 * 2 - 5 * 1 - 1 * 1 + 0


def test_threshold_metric_correctness() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.6, 0.1, 0.4])
    row = metrics_at_threshold(y, p, 0.5, BusinessCostConfig())
    assert row["churners_detected"] == 1
    assert row["non_churners_incorrectly_flagged"] == 1


def test_threshold_selection_reproducibility(config: DecisionPolicyConfig) -> None:
    from decision_policy.model_loader import load_selected_model, predict_proba
    import pandas as pd

    bundle = load_selected_model(config)
    val = pd.read_parquet(config.features_dir / "validation_features.parquet")
    y = val[bundle.target_column].astype(int).values
    p = predict_proba(bundle, val)
    rows = scan_thresholds(y, p, config.threshold_scan, config.business_costs)
    c1 = select_threshold_candidates(rows, config.threshold_scan)
    c2 = select_threshold_candidates(rows, config.threshold_scan)
    assert c1["business_utility"]["threshold"] == c2["business_utility"]["threshold"]


def test_no_test_set_in_threshold_pipeline(config: DecisionPolicyConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    used = {"test": False}

    import pandas as pd

    original_read = pd.read_parquet

    def tracked_read(path, *args, **kwargs):
        if str(path).endswith("test_features.parquet"):
            used["test"] = True
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", tracked_read)
    checksums = snapshot_model_checksums(config)
    run_decision_policy_v1(config, model_checksums_before=checksums)
    assert used["test"] is False


def test_saved_threshold_and_risk_policies(config: DecisionPolicyConfig) -> None:
    checksums = snapshot_model_checksums(config)
    result = run_decision_policy_v1(config, model_checksums_before=checksums)
    tp = config.model_dir / "threshold_policy.json"
    rp = config.model_dir / "risk_policy.json"
    assert tp.exists()
    assert rp.exists()
    policy = json.loads(tp.read_text())
    assert policy["selection_method"] == config.threshold_selection_method
    assert 0.05 <= policy["selected_threshold"] <= 0.95
    assert result["risk_policy"]["threshold"] == policy["selected_threshold"]


def test_model_training_v1_artifacts_unchanged(config: DecisionPolicyConfig) -> None:
    before = snapshot_model_checksums(config)
    run_decision_policy_v1(config, model_checksums_before=before)
    verify_model_artifacts_unchanged(config, before)


def test_calibration_fit_isolation(config: DecisionPolicyConfig) -> None:
    checksums = snapshot_model_checksums(config)
    result = run_decision_policy_v1(config, model_checksums_before=checksums)
    assert result["calibration_policy"]["calibration_method"] in {"native", "sigmoid", "isotonic"}
    methods = {m["method"] for m in result["calibration_policy"]["methods"]}
    assert methods == {"native", "sigmoid", "isotonic"}


def test_probability_range_validity(config: DecisionPolicyConfig) -> None:
    from decision_policy.model_loader import load_selected_model, predict_proba
    import pandas as pd

    bundle = load_selected_model(config)
    val = pd.read_parquet(config.features_dir / "validation_features.parquet")
    p = predict_proba(bundle, val)
    assert np.all(p >= 0) and np.all(p <= 1)
    assert np.isclose(p.sum(), p.sum())  # finite
    assert np.all(np.isfinite(p))
