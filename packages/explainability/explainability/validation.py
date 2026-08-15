from __future__ import annotations

from explainability.config import SENSITIVE_FEATURES


def assert_no_sensitive_features(feature_names: list[str]) -> None:
    present = SENSITIVE_FEATURES.intersection(feature_names)
    if present:
        raise ValueError(f"Sensitive features must not appear in explanations: {present}")
