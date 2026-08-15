from __future__ import annotations

from decision_policy.model_loader import LoadedLogisticModel, load_selected_model
from decision_policy.config import DecisionPolicyConfig


def load_model_for_explainability(project_root) -> LoadedLogisticModel:
    cfg = DecisionPolicyConfig.from_project_root(project_root)
    return load_selected_model(cfg)
