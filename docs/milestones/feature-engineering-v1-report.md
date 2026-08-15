# Feature Engineering V1 — Implementation Report

**Version:** `churn-features-v1.0.0`  
**Status:** Complete  
**Input:** `datasets/processed/preprocessing_v1/` (immutable)  
**Output:** `datasets/features/churn_features_v1/`  

---

## Summary

Deterministic, leakage-safe feature engineering fitted **on train only** and applied unchanged to validation and test. Preprocessing V1 splits preserved (no reshuffle).

---

## Deliverables

| Item | Path |
|------|------|
| Package | `packages/feature_engineering/feature_engineering/` |
| CLI | `python -m feature_engineering.run` |
| Notebook | `research/notebooks/03_feature_engineering_v1.ipynb` |
| Spec | `docs/features/churn-feature-engineering-v1.md` |

---

## Artifacts

```
datasets/features/churn_features_v1/
├── train_features.parquet
├── validation_features.parquet
├── test_features.parquet
├── feature_pipeline.joblib
├── feature_engineering_metadata.json
├── feature_definitions.json
├── feature_quality_report.json
└── feature_schema.json
```

---

## Verification

```bash
pip install -e ".[dev]"
python -m feature_engineering.run
pytest packages/feature_engineering/tests packages/preprocessing/tests -q
```

**Result:** 19 tests passed (11 FE + 8 preprocessing). Preprocessing artifact checksums verified unchanged.

---

## Feature counts

| Metric | Count |
|--------|------:|
| Preprocessing input features (per split row) | 36 |
| Engineered features added | 46 |
| Model feature matrix columns | 78 |
| Passthrough (id/target/fairness) | 4 |

---

## Boundaries honored

No model training, no SMOTE, no scaling, no raw/preprocessing artifact modification.

---

## Next milestone

Model Training V1 — see `docs/milestones/model-training-v1-report.md`.
