# Preprocessing V1 — Implementation Report

**Milestone:** Preprocessing Pipeline V1  
**Version:** `preprocessing-v1.0.0`  
**Date:** 2026-07-17  
**Status:** Complete  

---

## Summary

Implemented a deterministic, testable preprocessing pipeline for IBM Telco Customer Churn. Raw data remains frozen; all transformations run on an in-memory clone. Artifacts exported to `datasets/processed/preprocessing_v1/`.

---

## Deliverables

| Item | Location |
|------|----------|
| Production package | `packages/preprocessing/preprocessing/` |
| CLI entry | `python -m preprocessing.run` or `run-preprocessing-v1` |
| Milestone notebook | `research/notebooks/02_preprocessing_pipeline_v1.ipynb` |
| Artifacts | `datasets/processed/preprocessing_v1/` |
| Tests | `packages/preprocessing/tests/test_preprocessing_v1.py` (8 tests) |

---

## Approved decisions implemented

1. **TotalCharges** → numeric, blanks filled with `0` when `tenure=0`, `total_charges_was_missing` indicator, policy validation  
2. **Target** → `churn` (0/1), raw `Churn` not retained in processed (only in raw)  
3. **customer_id** preserved, excluded from model feature matrix  
4. **OneHotEncoder** fit on train split only, saved as `one_hot_encoder.joblib`  
5. **Add-on semantics** → explicit `has_internet_service` + `*_enabled` flags  
6. **No scaling** (XGBoost-ready)  
7. **Stratified 70/15/15** split, seed 42  
8. **scale_pos_weight** from train split only (no SMOTE)  
9. **Metrics config** recorded in metadata (no training)  
10. **Threshold policy** documented as post-training optimization  
11. **Fairness fields** `gender`, `senior_citizen` preserved, excluded from model features  

---

## Verification

```bash
cd customer-retention-platform
source .venv/bin/activate
pip install -e ".[dev]"
python -m preprocessing.run
pytest packages/preprocessing/tests -q
```

**Results:** 8/8 tests passed; raw SHA-256 unchanged after pipeline run.

---

## Raw immutability

| Check | Result |
|-------|--------|
| Pre/post raw checksum | Identical |
| Writes to `datasets/raw/` | None |

Raw file on disk: `Telco-Customer-Churn.csv` (per `metadata.json`; frozen checksum verified).

---

## Out of scope (honored)

Feature engineering (beyond approved preprocessing), model training, XGBoost, SHAP, API, GUI.

---

## Next milestone

Feature Engineering V1 per `docs/features/churn-feature-engineering-v1.md`, consuming `customer_churn_preprocessed.parquet`.
