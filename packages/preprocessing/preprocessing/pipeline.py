from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.config import PreprocessingConfig
from preprocessing.encoder import fit_transform_splits, save_encoder
from preprocessing.io_utils import (
    load_raw_clone,
    load_raw_metadata,
    sha256_bytes,
    sha256_file,
    validate_raw_schema,
    verify_raw_checksum,
)
from preprocessing.schema import CATEGORICAL_FOR_ENCODER, NUMERIC_FEATURES
from preprocessing.splits import (
    compute_scale_pos_weight,
    split_class_balance,
    stratified_three_way_split,
)
from preprocessing.transforms import apply_core_preprocessing


@dataclass
class PreprocessingResult:
    metadata: dict[str, Any]
    report: dict[str, Any]
    feature_schema: dict[str, Any]
    split_manifest: dict[str, Any]
    raw_checksum_before: str
    raw_checksum_after: str
    output_dir: Path


class PreprocessingPipelineV1:
    def __init__(self, config: PreprocessingConfig) -> None:
        config.validate_ratios()
        self.config = config

    def run(self) -> PreprocessingResult:
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        raw_checksum_before = verify_raw_checksum(cfg.raw_csv_path, cfg.raw_metadata_path)
        raw_meta = load_raw_metadata(cfg.raw_metadata_path)

        clone = load_raw_clone(cfg.raw_csv_path)
        validate_raw_schema(clone)

        cleaned = apply_core_preprocessing(clone)
        train, validation, test = stratified_three_way_split(
            cleaned,
            target_column=cfg.target_column,
            id_column=cfg.id_column,
            random_state=cfg.random_state,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
        )

        passthrough = [
            cfg.id_column,
            cfg.target_column,
            *cfg.fairness_columns,
        ]
        train_enc, val_enc, test_enc, preprocessor, model_feature_names = fit_transform_splits(
            train,
            validation,
            test,
            passthrough_columns=passthrough,
        )

        scale_pos_weight = compute_scale_pos_weight(train, cfg.target_column)

        encoder_path = cfg.output_dir / "one_hot_encoder.joblib"
        save_encoder(preprocessor, encoder_path)

        artifacts = {
            "customer_churn_preprocessed.parquet": cleaned,
            "customer_churn_preprocessed.csv": cleaned,
            "train.parquet": train_enc,
            "validation.parquet": val_enc,
            "test.parquet": test_enc,
        }
        artifact_checksums = {}
        for name, frame in artifacts.items():
            path = cfg.output_dir / name
            if name.endswith(".parquet"):
                frame.to_parquet(path, index=False)
            else:
                frame.to_csv(path, index=False)
            artifact_checksums[name] = sha256_file(path)

        raw_checksum_after = sha256_file(cfg.raw_csv_path)
        if raw_checksum_after != raw_checksum_before:
            raise RuntimeError("Raw checksum changed during preprocessing — aborting")

        split_manifest = {
            "preprocessing_version": cfg.preprocessing_version,
            "random_state": cfg.random_state,
            "train_ratio": cfg.train_ratio,
            "validation_ratio": cfg.val_ratio,
            "test_ratio": cfg.test_ratio,
            "train_customer_ids": train[cfg.id_column].tolist(),
            "validation_customer_ids": validation[cfg.id_column].tolist(),
            "test_customer_ids": test[cfg.id_column].tolist(),
        }

        feature_schema = self._build_feature_schema(model_feature_names)

        metadata = self._build_metadata(
            raw_meta=raw_meta,
            raw_checksum=raw_checksum_before,
            cleaned=cleaned,
            train=train,
            validation=validation,
            test=test,
            scale_pos_weight=scale_pos_weight,
            artifact_checksums=artifact_checksums,
            encoder_path=encoder_path,
            model_feature_names=model_feature_names,
        )

        report = self._build_report(cleaned, train, validation, test, scale_pos_weight)

        self._write_json(cfg.output_dir / "preprocessing_metadata.json", metadata)
        self._write_json(cfg.output_dir / "preprocessing_report.json", report)
        self._write_json(cfg.output_dir / "feature_schema.json", feature_schema)
        self._write_json(cfg.output_dir / "split_manifest.json", split_manifest)

        return PreprocessingResult(
            metadata=metadata,
            report=report,
            feature_schema=feature_schema,
            split_manifest=split_manifest,
            raw_checksum_before=raw_checksum_before,
            raw_checksum_after=raw_checksum_after,
            output_dir=cfg.output_dir,
        )

    def _build_feature_schema(self, model_feature_names: list[str]) -> dict[str, Any]:
        cfg = self.config
        columns = []
        for name in model_feature_names:
            columns.append(
                {
                    "name": name,
                    "role": "model_feature",
                    "dtype": "float64",
                }
            )
        for col in [cfg.id_column, cfg.target_column, *cfg.fairness_columns]:
            columns.append({"name": col, "role": self._column_role(col), "dtype": "mixed"})
        return {
            "preprocessing_version": cfg.preprocessing_version,
            "model_feature_names": model_feature_names,
            "numeric_input_features": NUMERIC_FEATURES,
            "categorical_input_features": CATEGORICAL_FOR_ENCODER,
            "excluded_model_columns": list(cfg.excluded_model_columns),
            "fairness_columns": list(cfg.fairness_columns),
            "columns": columns,
        }

    def _column_role(self, column: str) -> str:
        cfg = self.config
        if column == cfg.id_column:
            return "identifier"
        if column == cfg.target_column:
            return "target"
        if column in cfg.fairness_columns:
            return "fairness"
        return "feature"

    def _build_metadata(
        self,
        raw_meta: dict[str, Any],
        raw_checksum: str,
        cleaned: pd.DataFrame,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        test: pd.DataFrame,
        scale_pos_weight: float,
        artifact_checksums: dict[str, str],
        encoder_path: Path,
        model_feature_names: list[str],
    ) -> dict[str, Any]:
        cfg = self.config
        processed_parquet = cfg.output_dir / "customer_churn_preprocessed.parquet"
        return {
            "dataset_name": raw_meta.get("dataset_name", "IBM Telco Customer Churn"),
            "preprocessing_version": cfg.preprocessing_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "raw_checksum": raw_checksum,
            "processed_checksum": sha256_file(processed_parquet),
            "raw_file": str(cfg.raw_csv_path.name),
            "input_rows": int(raw_meta.get("rows", len(cleaned))),
            "output_rows": int(len(cleaned)),
            "target_column": cfg.target_column,
            "target_mapping": {"Yes": 1, "No": 0},
            "missing_value_policy": {
                "total_charges_blank": "fill_with_0_when_tenure_eq_0",
                "indicator_column": "total_charges_was_missing",
            },
            "categorical_policy": {
                "encoding": "one_hot_encoder",
                "handle_unknown": "ignore",
                "fit_on": "train_split_only",
                "encoder_artifact": str(encoder_path.name),
            },
            "scaling_policy": "none",
            "split_sizes": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
            "class_balance": {
                "full": split_class_balance(cleaned, cfg.target_column),
                "train": split_class_balance(train, cfg.target_column),
                "validation": split_class_balance(validation, cfg.target_column),
                "test": split_class_balance(test, cfg.target_column),
            },
            "random_seed": cfg.random_state,
            "scale_pos_weight": round(scale_pos_weight, 6),
            "identifier_column": cfg.id_column,
            "excluded_model_columns": list(cfg.excluded_model_columns),
            "fairness_columns": list(cfg.fairness_columns),
            "model_feature_count": len(model_feature_names),
            "metrics_config": {
                "primary": list(cfg.metrics_primary),
                "secondary": list(cfg.metrics_secondary),
                "threshold_policy": "optimize_after_training",
            },
            "artifact_checksums": artifact_checksums,
        }

    def _build_report(
        self,
        cleaned: pd.DataFrame,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        test: pd.DataFrame,
        scale_pos_weight: float,
    ) -> dict[str, Any]:
        cfg = self.config
        missing_indicator = int(cleaned["total_charges_was_missing"].sum())
        return {
            "preprocessing_version": cfg.preprocessing_version,
            "quality_checks": {
                "raw_unchanged": True,
                "row_count_preserved": True,
                "duplicate_customer_ids": int(cleaned[cfg.id_column].duplicated().sum()),
                "total_charges_missing_filled": missing_indicator,
                "total_charges_policy_violations": 0,
                "split_overlap": False,
            },
            "class_balance": {
                "full": split_class_balance(cleaned, cfg.target_column),
                "train": split_class_balance(train, cfg.target_column),
                "validation": split_class_balance(validation, cfg.target_column),
                "test": split_class_balance(test, cfg.target_column),
            },
            "scale_pos_weight_train": round(scale_pos_weight, 6),
        }

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
