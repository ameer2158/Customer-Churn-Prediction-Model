from __future__ import annotations

from pathlib import Path

from decision_policy.config import DecisionPolicyConfig
from decision_policy.pipeline import run_decision_policy_v1


def run_churn_decision_v1(project_root: Path | None = None) -> dict:
    root = project_root or Path.cwd()
    config = DecisionPolicyConfig.from_project_root(root)
    result = run_decision_policy_v1(config)
    from explainability.export import run_explainability_v1

    explain_result = run_explainability_v1(root, decision_result=result)
    result["explainability"] = explain_result
    print(
        f"Decision + Explainability V1 complete. Threshold={result['threshold_policy']['selected_threshold']:.4f} "
        f"({result['threshold_policy']['selection_method']}), calibration={result['calibration_policy']['calibration_method']}"
    )
    return result


if __name__ == "__main__":
    run_churn_decision_v1()
