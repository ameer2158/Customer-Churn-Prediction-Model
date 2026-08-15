from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_hardening.config import HardeningConfig
from model_hardening.cross_validation import load_train_val_frames
from model_hardening.features_v1_1 import feature_family


def _family_sets(feature_names: list[str]) -> dict[str, list[str]]:
    families = {}
    for f in feature_names:
        fam = feature_family(f)
        families.setdefault(fam, []).append(f)
    return families


def run_feature_ablation(config: HardeningConfig, reg_hp: dict) -> dict[str, Any]:
    train, val, all_names = load_train_val_frames(config)
    v1_train = pd.read_parquet(config.feature_set_v1_dir / "train_features.parquet")
    v1_val = pd.read_parquet(config.feature_set_v1_dir / "validation_features.parquet")
    passthrough = {"customer_id", "churn", "gender", "senior_citizen"}
    v1_names = [c for c in v1_train.columns if c not in passthrough]
    prep_schema = __import__("json").loads(
        (config.preprocessing_metadata_path.parent / "feature_schema.json").read_text()
    )
    prep_names = prep_schema["model_feature_names"]

    combined = pd.concat([train, val], ignore_index=True)
    v1_combined = pd.concat([v1_train, v1_val], ignore_index=True)
    y = combined[config.target_column].astype(int)

    scenarios = {
        "preprocessed_only": prep_names,
        "feature_engineering_v1_full": v1_names,
        "cleaned_v1_1": all_names,
    }
    families = _family_sets(all_names)
    for fam, cols in families.items():
        if len(cols) >= 3:
            scenarios[f"family_{fam}"] = cols

    clf_kwargs = {
        k: v
        for k, v in reg_hp.items()
        if k in {"C", "penalty", "solver", "class_weight", "l1_ratio"}
    }
    results = []
    for label, cols in scenarios.items():
        source = v1_combined if label in {"preprocessed_only", "feature_engineering_v1_full"} else combined
        available = [c for c in cols if c in source.columns]
        X = source[available]
        y_local = source[config.target_column].astype(int)
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, random_state=config.random_state, **clf_kwargs),
                ),
            ]
        )
        pipe.fit(X, y_local)
        proba = pipe.predict_proba(X)[:, 1]
        results.append(
            {
                "scenario": label,
                "feature_count": len(available),
                "train_val_pr_auc": float(average_precision_score(y_local, proba)),
            }
        )
    return {"scenarios": results, "note": "Ablation PR-AUC on train+val (test excluded)."}
