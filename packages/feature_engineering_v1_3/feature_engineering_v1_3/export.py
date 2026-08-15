from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd

from feature_engineering_v1_3.config import ALL_V13_FEATURES, FeatureEngineeringV13Config
from feature_engineering_v1_3.quality import build_quality_report, validate_feature_outputs
from feature_engineering_v1_3.transformer import ChurnFeatureTransformerV13
from feature_engineering_v1_3.utils import sha256_file, utc_now_iso, write_json


def export_v13_features(config: FeatureEngineeringV13Config) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(config.input_features_dir / "train_features.parquet")
    validation = pd.read_parquet(config.input_features_dir / "validation_features.parquet")
    test = pd.read_parquet(config.input_features_dir / "test_features.parquet")

    transformer = ChurnFeatureTransformerV13(config).fit(train)
    train_out = transformer.transform(train)
    val_out = transformer.transform(validation)
    test_out = transformer.transform(test)
    validate_feature_outputs(train_out, val_out, test_out, transformer, config)

    artifacts = {
        "train_features.parquet": train_out,
        "validation_features.parquet": val_out,
        "test_features.parquet": test_out,
    }
    artifact_checksums = {}
    for name, frame in artifacts.items():
        path = config.output_dir / name
        frame.to_parquet(path, index=False)
        artifact_checksums[name] = sha256_file(path)

    pipeline_path = config.output_dir / "feature_pipeline.joblib"
    joblib.dump(transformer, pipeline_path)

    v11_schema = json.loads((config.input_features_dir / "feature_schema.json").read_text())
    model_features = transformer.get_model_feature_names()
    quality = build_quality_report(
        train_in=train,
        train_out=train_out,
        val_out=val_out,
        test_out=test_out,
        model_features=model_features,
        transformer=transformer,
    )

    definitions = {
        "feature_set_version": config.feature_set_version,
        "source_feature_set": "churn-features-v1.1.0",
        "features": [
            {
                "name": name,
                "family": _feature_family(name),
                "inclusion_status_v1_3": "candidate",
                "leakage_risk": "low",
            }
            for name in ALL_V13_FEATURES
        ],
    }

    feature_schema = {
        "feature_set_version": config.feature_set_version,
        "model_feature_count": len(model_features),
        "model_feature_names": model_features,
        "v11_feature_count": len(v11_schema["model_feature_names"]),
        "v13_feature_count": len(ALL_V13_FEATURES),
        "lineage": "Derived from churn-features-v1.1.0 parquets with additive V1.3 features.",
    }

    metadata = {
        "feature_set_version": config.feature_set_version,
        "source_features_dir": str(config.input_features_dir),
        "created_at": utc_now_iso(),
        "configuration": {
            "high_charge_quantile": config.high_charge_quantile,
            "low_addon_ratio_quantile": config.low_addon_ratio_quantile,
            "revenue_risk_quantile": config.revenue_risk_quantile,
            "random_state": config.random_state,
        },
        "train_fitted_parameters": quality["train_fitted_parameters"],
        "feature_order": transformer.feature_order,
        "model_feature_names": model_features,
        "v13_feature_names": ALL_V13_FEATURES,
        "artifact_checksums": artifact_checksums,
        "pipeline_artifact": pipeline_path.name,
    }

    write_json(config.output_dir / "feature_engineering_metadata.json", metadata)
    write_json(config.output_dir / "feature_definitions.json", definitions)
    write_json(config.output_dir / "feature_quality_report.json", quality)
    write_json(config.output_dir / "feature_schema.json", feature_schema)

    return {
        "metadata": metadata,
        "quality": quality,
        "feature_schema": feature_schema,
        "output_dir": config.output_dir,
        "transformer": transformer,
    }


def _feature_family(name: str) -> str:
    from feature_engineering_v1_3.config import FEATURE_FAMILIES

    for family, cols in FEATURE_FAMILIES.items():
        if name in cols:
            return family
    return "other"
