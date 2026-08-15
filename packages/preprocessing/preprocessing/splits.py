from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_three_way_split(
    frame: pd.DataFrame,
    target_column: str,
    id_column: str,
    random_state: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0")

    train_val, test = train_test_split(
        frame,
        test_size=test_ratio,
        random_state=random_state,
        stratify=frame[target_column],
    )
    relative_val = val_ratio / (train_ratio + val_ratio)
    train, validation = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=random_state,
        stratify=train_val[target_column],
    )
    _assert_no_overlap(train, validation, test, id_column)
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def _assert_no_overlap(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    id_column: str,
) -> None:
    train_ids = set(train[id_column])
    val_ids = set(validation[id_column])
    test_ids = set(test[id_column])
    if train_ids & val_ids:
        raise ValueError("Train/validation overlap detected")
    if train_ids & test_ids:
        raise ValueError("Train/test overlap detected")
    if val_ids & test_ids:
        raise ValueError("Validation/test overlap detected")


def compute_scale_pos_weight(train: pd.DataFrame, target_column: str) -> float:
    positives = int((train[target_column] == 1).sum())
    negatives = int((train[target_column] == 0).sum())
    if positives == 0:
        raise ValueError("No positive samples in training split")
    return negatives / positives


def split_class_balance(frame: pd.DataFrame, target_column: str) -> dict[str, float | int]:
    counts = frame[target_column].value_counts().to_dict()
    total = len(frame)
    return {
        "rows": total,
        "churn_0": int(counts.get(0, 0)),
        "churn_1": int(counts.get(1, 0)),
        "churn_rate_pct": round(100 * counts.get(1, 0) / total, 4),
    }
