from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from preprocessing.schema import CATEGORICAL_FOR_ENCODER, NUMERIC_FEATURES


def build_one_hot_encoder() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_preprocessor() -> ColumnTransformer:
    categorical = CATEGORICAL_FOR_ENCODER
    numeric = NUMERIC_FEATURES
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric),
            ("cat", build_one_hot_encoder(), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_transform_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    passthrough_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ColumnTransformer, list[str]]:
    preprocessor = build_preprocessor()
    feature_input = NUMERIC_FEATURES + CATEGORICAL_FOR_ENCODER

    train_x = preprocessor.fit_transform(train[feature_input])
    val_x = preprocessor.transform(validation[feature_input])
    test_x = preprocessor.transform(test[feature_input])

    feature_names = preprocessor.get_feature_names_out().tolist()
    train_encoded = pd.DataFrame(train_x, columns=feature_names, index=train.index)
    val_encoded = pd.DataFrame(val_x, columns=feature_names, index=validation.index)
    test_encoded = pd.DataFrame(test_x, columns=feature_names, index=test.index)

    for col in passthrough_columns:
        train_encoded[col] = train[col].values
        val_encoded[col] = validation[col].values
        test_encoded[col] = test[col].values

    return train_encoded, val_encoded, test_encoded, preprocessor, feature_names


def save_encoder(preprocessor: ColumnTransformer, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)


def load_encoder(path: Path) -> ColumnTransformer:
    return joblib.load(path)
