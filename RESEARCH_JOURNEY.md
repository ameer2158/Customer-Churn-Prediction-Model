# Research Journey — Profile / CRM Model V1

This document describes the **reproducible ML pipeline** from raw Telco data to the frozen model `logistic-v1.2`.

---

## Design principles

1. **Frozen splits** — Train/validation/test (70/15/15, seed 42) created once in notebook 02; never re-split.
2. **Immutable artifacts** — Each stage verifies upstream checksums before running.
3. **Logic in packages** — Notebooks are runbooks; code lives under `packages/`.
4. **Validation-only selection** — Models and thresholds chosen on validation; test reported once.
5. **Promotion discipline** — Later experiments (v1.3) only promoted if they beat v1.2 with guardrails.

---

## Pipeline diagram

```
Raw IBM Telco CSV
       ↓  02 Preprocessing V1
datasets/processed/preprocessing_v1/
       ↓  03 Feature Engineering V1
datasets/features/churn_features_v1/   (78 model features)
       ↓  04 Model Training V1
models/{dummy,logistic,random_forest,xgboost}/ + registry
       ↓  05 Threshold / Calibration / Explainability
threshold 0.24 (business utility), SHAP, coefficients
       ↓  06 Model Hardening V1.1
churn_features_v1_1/ (67 features), logistic-v1.1
       ↓  07 Logistic Tuning V1.2
models/logistic-v1.2/  ★ PRODUCTION
       ↓  08–09 Optional experiments (not promoted)
```

---

## Milestone details

### Notebook 02 — Preprocessing V1

**Package:** `preprocessing` · **CLI:** `run-preprocessing-v1`

- Clean TotalCharges, encode target, one-hot categoricals
- Stratified split; fit encoder on train only
- Exclude from model matrix: `customer_id`, `churn`, `gender`, `senior_citizen`

**Output:** `datasets/processed/preprocessing_v1/`

---

### Notebook 03 — Feature Engineering V1

**Package:** `feature_engineering` · **CLI:** `run-feature-engineering-v1`

- Add **46 engineered features** (lifecycle, billing, interactions, etc.)
- Fit billing quantiles on **train only** (leakage-safe)
- Export `feature_schema.json` with exact `model_feature_names`

**Output:** `datasets/features/churn_features_v1/` (82 columns total, 78 for model)

**Code hub:** `packages/feature_engineering/feature_engineering/transformer.py`

---

### Notebook 04 — Model Training V1

**Package:** `model_training` · **CLI:** `run-model-training-v1`

- Train 4 algorithms from `configs/models/*.yaml`
- Select best by **validation PR-AUC**
- **Winner: logistic** (0.639 val PR-AUC)

**Output:** `models/model_registry.json`, per-algorithm artifacts, `plots/`

---

### Notebook 05 — Threshold & Explainability

**Packages:** `decision_policy`, `explainability` · **CLI:** `run-churn-decision-v1`

- Scan thresholds on validation; select **0.24** via business utility (FN cost 5× FP)
- Global coefficients, odds ratios, SHAP (LinearExplainer)
- Calibration comparison (sigmoid selected for reporting)

**Output:** `models/logistic/threshold_policy.json`, `reports/global_explainability.json`

---

### Notebook 06 — Model Hardening V1.1

**Package:** `model_hardening` · **CLI:** `run-model-hardening-v1-1`

- Redundancy audit (exact duplicate features removed)
- Feature ablation: preprocessed-only (0.662) vs full FE (0.674) PR-AUC
- Cleaner feature set: **67 columns** → `churn_features_v1_1`

**Output:** `models/logistic-v1.1/`, `reports/feature_ablation_v1_1.json`

---

### Notebook 07 — Logistic Tuning V1.2

**Package:** `model_optimization` · **CLI:** `run-logistic-tuning-v1-2`

- Grid search: elastic-net, C, l1_ratio, solver
- 5-fold CV on train; single test evaluation
- **Promoted:** `logistic-v1.2` (C=0.1, l1_ratio=0.75, saga)

**Output:** `models/logistic-v1.2/model.joblib`

---

### Notebooks 08–09 — Not promoted

- **08:** Feature engineering v1.3 — no gain over v1.2
- **09:** Imbalance class_weight optimization — no gain over v1.2

**Decision:** `KEEP_LOGISTIC_V1_2`

---

## Reproducing end-to-end

```bash
source .venv/bin/activate
./scripts/download_data.sh
run-preprocessing-v1
run-feature-engineering-v1
run-model-training-v1
run-churn-decision-v1
run-model-hardening-v1-1
run-logistic-tuning-v1-2
run-feature-engineering-v1-3      # optional evaluation
run-imbalance-optimization-v1-3 # optional evaluation
```

Expected runtime: minutes on IBM Telco (~7K rows).

---

## Version lineage

| Version | Description |
|---------|-------------|
| `models/logistic/` | Notebook 04 winner (78 features) |
| `models/logistic-v1.1/` | Hardened features (67 cols) |
| **`models/logistic-v1.2/`** | **Tuned — frozen production** |
