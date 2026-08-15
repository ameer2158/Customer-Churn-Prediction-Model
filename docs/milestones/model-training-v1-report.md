# Model Training V1 — Implementation Report

**Version:** `model-training-v1.0.0`  
**Status:** Complete  
**Input:** `datasets/features/churn_features_v1/` (immutable, checksum-verified)  
**Output:** `models/`, `experiments/experiment_001/`, `reports/`, `plots/`  

---

## Summary

Reusable training platform built on `TrainerBase`: four classifiers trained on the same 78-column feature matrix with stratified train/validation/test splits from Feature Engineering V1. Models are ranked by **validation PR-AUC**; the registry records full val/test metrics, timing, dataset checksums, and per-model inference contracts. No hyperparameter search, calibration tuning, SHAP, or serving layer in this milestone.

---

## Deliverables

| Item | Path |
|------|------|
| Package | `packages/model_training/model_training/` |
| Model configs | `configs/models/{dummy,logistic,random_forest,xgboost}.yaml` |
| CLI | `python -m model_training.run` / `run-model-training-v1` |
| Notebook | `research/notebooks/04_model_training_v1.ipynb` |

---

## Artifacts

```
models/
├── model_registry.json
├── dummy/          (model.joblib, metrics.json, inference_contract.json, …)
├── logistic/
├── random_forest/
└── xgboost/

experiments/experiment_001/experiment.json
reports/model_comparison.{json,md}
plots/
├── metric_comparison.png
└── {dummy,logistic,random_forest,xgboost}/  (ROC, PR, calibration, confusion)
```

---

## Model selection (validation PR-AUC)

| Rank | Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC |
|------|-------|------------|-------------|-------------|
| 1 | **logistic** | 0.6393 | 0.8365 | 0.6789 |
| 2 | random_forest | 0.6371 | 0.8287 | 0.6479 |
| 3 | xgboost | 0.6317 | 0.8254 | 0.6337 |
| 4 | dummy | 0.2666 | 0.5020 | 0.2568 |

**Selected model:** `logistic` (highest validation PR-AUC under fixed default hyperparameters). XGBoost uses `scale_pos_weight` from preprocessing metadata (~2.768) but did not outperform linear/logistic baselines on PR-AUC in V1.

---

## Data & lineage

| Item | Value |
|------|-------|
| Feature set | `churn-features-v1.0.0` |
| Preprocessing | `preprocessing-v1.0.0` |
| Train / val / test rows | 4929 / 1057 / 1057 |
| Model feature columns | 78 |
| Primary metric | `pr_auc` |

Feature parquet checksums in `model_registry.json` match `feature_engineering_metadata.json`.

---

## Verification

```bash
pip install -e ".[dev]"
python -m model_training.run
pytest packages/preprocessing/tests packages/feature_engineering/tests packages/model_training/tests -q
```

**Result:** 24 tests passed (8 preprocessing + 11 feature engineering + 5 model training).

---

## Boundaries honored

- Raw CSV and preprocessing V1 artifacts not modified during training  
- Feature engineering artifacts verified read-only before train  
- No SMOTE, no feature scaling in training V1  
- No SHAP, GPT, FastAPI, GUI, or hyperparameter tuning  

---

## Next

Threshold, calibration, and explainability V1 — see `docs/milestones/threshold-calibration-explainability-v1-report.md`.
