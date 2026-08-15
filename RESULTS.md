# Results — Profile / CRM Model V1

Official frozen candidate: **`models/logistic-v1.2/`**  
Test set: **1,057 customers** (~26.5% churn rate)

---

## Production model (logistic-v1.2) — test metrics

| Metric | Value |
|--------|------:|
| **PR-AUC** | **0.6817** |
| **ROC-AUC** | **0.8577** |
| Precision @ 0.5 | 0.6787 |
| Recall @ 0.5 | 0.5357 |
| F1 @ 0.5 | 0.5988 |
| Brier score | 0.1312 |
| Log loss | 0.4001 |

**5-fold CV (train):** mean PR-AUC **0.6711** (±0.0100)

**Model config:** elastic-net logistic, C=0.1, l1_ratio=0.75, solver=saga, StandardScaler in pipeline, ~29 non-zero coefficients.

Source: `docs/modeling/profile-crm-model-v1-status.md`

---

## Top-20% capacity policy (test)

When flagging the **highest-risk 20%** of customers:

| Metric | Value |
|--------|------:|
| Customers flagged | 212 |
| Precision | ~0.693 |
| Recall | ~0.525 |

---

## Model comparison — notebook 04 (V1 features)

Selection metric: **validation PR-AUC**. Test shown for reporting only.

| Rank | Algorithm | Val PR-AUC | Test PR-AUC | Train time |
|------|-----------|----------:|------------:|-----------:|
| 1 | **Logistic** | **0.639** | **0.679** | 0.03 s |
| 2 | Random Forest | 0.637 | 0.648 | 0.28 s |
| 3 | XGBoost | 0.632 | 0.634 | 0.47 s |
| 4 | Dummy | 0.267 | 0.257 | <0.001 s |

Source: `models/model_registry.json`, `reports/model_comparison.md`

---

## Logistic V1 — confusion matrix @ threshold 0.5

### Validation (1,057 customers, 281 churners)

| | Pred No | Pred Churn |
|--|--------:|-----------:|
| **Actual No** | 567 | 209 |
| **Actual Churn** | 59 | **222** |

- **Recall:** 79.0% (222/281 churners caught)
- **Precision:** 51.5% (222/431 flagged)

### Test (1,057 customers, 280 churners)

| | Pred No | Pred Churn |
|--|--------:|-----------:|
| **Actual No** | 562 | 215 |
| **Actual Churn** | 52 | **228** |

- **Recall:** 81.4%
- **Precision:** 51.5%

---

## Threshold policy — notebook 05

Selected on **validation only** (`models/logistic/threshold_policy.json`):

| Method | Threshold | Recall | Precision |
|--------|----------:|-------:|----------:|
| **Business utility (selected)** | **0.24** | **91.5%** | 41.0% |
| Baseline | 0.50 | 79.0% | 51.5% |
| Max F1 | 0.54 | 75.1% | 54.1% |

Business utility penalizes missed churners 5× more than false alarms.

---

## Feature engineering impact (ablation)

| Scenario | Features | Train+Val PR-AUC |
|----------|----------|-----------------:|
| Preprocessed only | 32 | 0.662 |
| Full FE v1 | 78 | **0.674** |
| Cleaned v1.1 | 67 | **0.674** |

Source: `reports/feature_ablation_v1_1.json`

---

## Top engineered features (V1 logistic coefficients)

By |coefficient| on engineered columns only:

1. `risk_new_customer_month_to_month` — interaction flag
2. `tenure_charge_interaction` — tenure × monthly charges
3. `is_fiber_customer` — fiber internet indicator
4. `monthly_charge_to_total_charge_ratio`
5. `is_new_customer` — tenure ≤ 6 months

Source: `reports/global_explainability.json`

---

## Promotion history

| Version | Outcome |
|---------|---------|
| logistic (V1) | Initial winner |
| logistic-v1.1 | Hardened features |
| **logistic-v1.2** | **Promoted — frozen** |
| v1.3 FE / imbalance | Not promoted — no meaningful gain |
