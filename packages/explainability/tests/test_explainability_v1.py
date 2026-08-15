from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from decision_policy.artifacts import snapshot_model_checksums
from decision_policy.config import DecisionPolicyConfig
from decision_policy.pipeline import run_decision_policy_v1
from explainability.coefficients import extract_coefficients
from explainability.config import SENSITIVE_FEATURES, ExplainabilityConfig
from explainability.export import run_explainability_v1
from explainability.feature_labels import readable_label
from explainability.local_explanations import explain_customer_coefficients
from explainability.model_loader import load_model_for_explainability
from explainability.shap_explainer import shap_contributions
from explainability.validation import assert_no_sensitive_features


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@pytest.fixture
def config(project_root: Path) -> ExplainabilityConfig:
    return ExplainabilityConfig.from_project_root(project_root)


@pytest.fixture
def decision_result(project_root: Path) -> dict:
    dcfg = DecisionPolicyConfig.from_project_root(project_root)
    checksums = snapshot_model_checksums(dcfg)
    return run_decision_policy_v1(dcfg, model_checksums_before=checksums)


def test_sensitive_feature_exclusion(project_root: Path) -> None:
    bundle = load_model_for_explainability(project_root)
    assert_no_sensitive_features(bundle.feature_names)
    for s in SENSITIVE_FEATURES:
        assert s not in bundle.feature_names


def test_coefficient_and_odds_ratio(project_root: Path) -> None:
    bundle = load_model_for_explainability(project_root)
    coef_df, _ = extract_coefficients(bundle)
    assert len(coef_df) == len(bundle.feature_names)
    assert np.allclose(coef_df["odds_ratio"], np.exp(coef_df["coefficient"]))


def test_readable_feature_mapping() -> None:
    assert "month" in readable_label("is_month_to_month").lower() or "Month" in readable_label(
        "contract_Month-to-month"
    )


def test_local_explanation_consistency(project_root: Path, decision_result: dict) -> None:
    bundle = load_model_for_explainability(project_root)
    row = decision_result["validation_frame"].iloc[0]
    from decision_policy.model_loader import predict_proba

    p = float(predict_proba(bundle, row.to_frame().T)[0])
    threshold = decision_result["threshold_policy"]["selected_threshold"]
    exp = explain_customer_coefficients(bundle, row, p, threshold, "medium", top_k=3)
    assert exp.churn_probability == pytest.approx(p)
    assert exp.predicted_class == int(p >= threshold)


def test_shap_output_shape(project_root: Path, decision_result: dict) -> None:
    bundle = load_model_for_explainability(project_root)
    val = decision_result["validation_frame"]
    bg = val[bundle.feature_names].head(100)
    row = val.iloc[0]
    values = shap_contributions(bundle, row, background=bg)
    if values is not None:
        assert values.shape == (len(bundle.feature_names),)


def test_explainability_end_to_end(project_root: Path, decision_result: dict) -> None:
    result = run_explainability_v1(project_root, decision_result=decision_result)
    assert (project_root / "reports/global_explainability.json").exists()
    for name in ["high_risk", "medium_risk", "low_risk", "false_positive", "false_negative"]:
        path = project_root / "reports/customer_explanations" / f"{name}.json"
        assert path.exists()
        payload = json.loads(path.read_text())
        assert "top_risk_drivers" in payload
        assert "caused" not in payload.get("disclaimer", "").lower()


def test_deterministic_global_explainability(project_root: Path, decision_result: dict) -> None:
    r1 = run_explainability_v1(project_root, decision_result=decision_result)
    r2 = run_explainability_v1(project_root, decision_result=decision_result)
    assert r1["global_explainability"]["coefficients"] == r2["global_explainability"]["coefficients"]
