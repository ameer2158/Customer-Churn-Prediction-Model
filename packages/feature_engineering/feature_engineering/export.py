from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from feature_engineering.config import FeatureEngineeringConfig
from feature_engineering.io_utils import sha256_file, verify_preprocessing_artifacts
from feature_engineering.schema import ENGINEERED_FEATURE_NAMES
from feature_engineering.transformer import ChurnFeatureTransformerV1
from feature_engineering.validation import build_quality_report, validate_feature_outputs


class FeatureEngineeringPipelineV1:
    def __init__(self, config: FeatureEngineeringConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        preprocessing_checksums = verify_preprocessing_artifacts(cfg.preprocessing_input_dir)

        train = pd.read_parquet(cfg.preprocessing_input_dir / "train.parquet")
        validation = pd.read_parquet(cfg.preprocessing_input_dir / "validation.parquet")
        test = pd.read_parquet(cfg.preprocessing_input_dir / "test.parquet")

        transformer = ChurnFeatureTransformerV1(cfg).fit(train)
        train_out = transformer.transform(train)
        val_out = transformer.transform(validation)
        test_out = transformer.transform(test)

        validate_feature_outputs(train_out, val_out, test_out, transformer, cfg)

        artifacts = {
            "train_features.parquet": train_out,
            "validation_features.parquet": val_out,
            "test_features.parquet": test_out,
        }
        artifact_checksums = {}
        for name, frame in artifacts.items():
            path = cfg.output_dir / name
            frame.to_parquet(path, index=False)
            artifact_checksums[name] = sha256_file(path)

        pipeline_path = cfg.output_dir / "feature_pipeline.joblib"
        joblib.dump(transformer, pipeline_path)

        preprocessing_meta = json.loads(
            (cfg.preprocessing_input_dir / "preprocessing_metadata.json").read_text()
        )
        model_features = transformer.get_model_feature_names()
        definitions = self._build_definitions(transformer)
        quality = build_quality_report(
            train_in=train,
            train_out=train_out,
            val_out=val_out,
            test_out=test_out,
            model_features=model_features,
            transformer=transformer,
        )

        metadata = {
            "dataset_name": preprocessing_meta.get("dataset_name"),
            "feature_set_version": cfg.feature_set_version,
            "preprocessing_version": cfg.preprocessing_version,
            "preprocessing_artifact_checksums": preprocessing_checksums,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "configuration": {
                "tenure_new_max": cfg.tenure_new_max,
                "tenure_early_max": cfg.tenure_early_max,
                "tenure_loyal_min": cfg.tenure_loyal_min,
                "high_charge_quantile": cfg.high_charge_quantile,
                "random_state": cfg.random_state,
            },
            "train_fitted_parameters": {
                "monthly_charge_quantiles": transformer.billing_fit_state.charge_quantiles.tolist(),
                "high_charge_threshold": transformer.billing_fit_state.high_charge_threshold,
            },
            "feature_order": transformer.feature_order,
            "model_feature_names": model_features,
            "engineered_feature_names": ENGINEERED_FEATURE_NAMES,
            "excluded_model_columns": list(cfg.excluded_model_columns),
            "fairness_columns": list(cfg.fairness_columns),
            "artifact_checksums": artifact_checksums,
            "pipeline_artifact": pipeline_path.name,
        }

        feature_schema = {
            "feature_set_version": cfg.feature_set_version,
            "model_feature_count": len(model_features),
            "engineered_feature_count": len(ENGINEERED_FEATURE_NAMES),
            "model_feature_names": model_features,
            "excluded_model_columns": list(cfg.excluded_model_columns),
            "passthrough_columns": ["customer_id", "churn", *cfg.fairness_columns],
        }

        self._write_json(cfg.output_dir / "feature_engineering_metadata.json", metadata)
        self._write_json(cfg.output_dir / "feature_definitions.json", definitions)
        self._write_json(cfg.output_dir / "feature_quality_report.json", quality)
        self._write_json(cfg.output_dir / "feature_schema.json", feature_schema)

        return {
            "metadata": metadata,
            "quality": quality,
            "feature_schema": feature_schema,
            "output_dir": cfg.output_dir,
        }

    def _build_definitions(self, transformer: ChurnFeatureTransformerV1) -> dict[str, Any]:
        fit = {
            "monthly_charge_quantiles": transformer.billing_fit_state.charge_quantiles.tolist(),
            "high_charge_threshold": transformer.billing_fit_state.high_charge_threshold,
        }
        defs = []
        for name in ENGINEERED_FEATURE_NAMES:
            defs.append(
                {
                    "name": name,
                    "inclusion_status_v1": "included",
                    "fitting_required": name
                    in {"monthly_charge_bucket", "monthly_charge_percentile"},
                    "train_fitted_parameters": fit
                    if name in {"monthly_charge_bucket", "monthly_charge_percentile"}
                    else None,
                    "leakage_risk": "low",
                }
            )
        return {"feature_set_version": self.config.feature_set_version, "features": defs}

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
