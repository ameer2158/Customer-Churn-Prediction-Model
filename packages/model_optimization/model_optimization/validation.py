from __future__ import annotations

from model_optimization.grid_builder import is_valid_combination


def assert_no_test_in_tuning_paths(config) -> None:
    """Test parquet must not be loaded during grid search."""
    from model_optimization.tuning_runner import load_tuning_data

    X, y, names = load_tuning_data(config)
    assert len(X) == 4929 + 1057
