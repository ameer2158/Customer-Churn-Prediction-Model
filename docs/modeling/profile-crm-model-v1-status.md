# Profile / CRM Model V1 — Official Status

**Track ID:** `profile_crm_model_v1`  
**Scientific status:** `RESEARCH_COMPLETE`  
**Frozen candidate:** `models/logistic-v1.2/`  
**Verified at:** 2026-07-22T08:08:00.308186+00:00  
**Governance note:** Status/governance note only — **not** equivalent to Behavior Model V2 production registry.

---

## 1. Model identity

| Field | Value |
| --- | --- |
| Display name | Profile / CRM Model V1 |
| Domain | IBM Telco Customer Churn |
| Algorithm | Elastic-net Logistic Regression |
| Version | logistic-v1.2 |
| Feature contract | churn-features-v1.1.0 (~67 columns) |
| Probability policy | Native `predict_proba` |

## 2. Business objective

Estimate churn risk from **customer profile, account, plan, subscription and billing attributes** to support offline ranking and capacity-aware outreach research on Telco-like CRM data.

## 3. Dataset and population

- **Dataset:** IBM Telco Customer Churn
- **Grain:** one row per customer
- **Test n:** 1,057 (churn rate ≈ 26.5%)
- **Splits:** fixed preprocessing V1 train / validation / test (no reshuffle in later milestones)

## 4. Signal families

Tenure/lifecycle, contract commitment, payment method, charges/billing, internet and add-on bundles, household stability proxies (partner/dependents), engineered risk interactions.

## 5. What the model does not use

- Listening / usage-log behavior
- KKBox temporal events
- Snapshot-entity monthly churn labels from Behavior V2
- Any fusion with Behavior Model V2

## 6. Notebook / milestone history (02–09)

| Notebook | Milestone | Role |
| --- | --- | --- |
| 02 | Preprocessing V1 | Clean Telco data, freeze splits |
| 03 | Feature Engineering V1 | Profile/CRM feature matrix |
| 04 | Model Training V1 | Logistic selected among baselines |
| 05 | Threshold / calibration / explainability | Operating-point exploration |
| 06 | Model Hardening V1.1 | Hardened logistic baseline |
| 07 | Logistic HPO V1.2 | **Promoted frozen candidate** |
| 08 | FE improvement V1.3 | Evaluated; **not promoted** |
| 09 | Imbalance optimization V1.3 | Evaluated; **not promoted** |

## 7. Preprocessing and feature engineering

- Preprocessing artifacts: `datasets/processed/preprocessing_v1/`
- Features used by V1.2: `datasets/features/churn_features_v1_1/`
- Fairness fields such as gender/senior citizen excluded from model matrix where documented in preprocessing V1

## 8. Frozen model configuration

```
penalty=elasticnet
C=0.1
l1_ratio=0.75
solver=saga
class_weight=None
continuous features scaled (inside pipeline)
~29 non-zero coefficients
```

Artifact: `models/logistic-v1.2/model.joblib` (sklearn Pipeline)

## 9. Frozen evaluation metrics (test)

| Metric | Value |
| --- | ---: |
| PR-AUC | 0.6817 |
| ROC-AUC | 0.8577 |
| Precision @ 0.5 | 0.6787 |
| Recall @ 0.5 | 0.5357 |
| F1 @ 0.5 | 0.5988 |
| Brier | 0.1312 |
| Log Loss | 0.4001 |

CV (train, 5-fold): mean PR-AUC **0.6711** (±0.0100)

## 10. Top-20% capacity metrics (test)

| Metric | Value |
| --- | ---: |
| Customers flagged | 212 |
| Precision | ≈ 0.693 |
| Recall | ≈ 0.525 |

## 11. Calibration decision

Native probabilities retained. No promoted post-hoc calibrator for the frozen V1.2 candidate.

## 12. Threshold status

Default evaluation cut **0.5** and top-20% capacity policy are documented research operating points. This track did **not** receive Behavior-V2-style multi-policy retention threshold governance.

## 13. Version history

| Version | Result |
| --- | --- |
| logistic V1 | Initial training winner |
| logistic-v1.1 | Hardening baseline |
| **logistic-v1.2** | **Tuned; promoted** |
| logistic-v1.3 (FE / imbalance) | Equivalent / no gain; **not promoted** |

## 14. Promotion decision

**KEEP_LOGISTIC_V1_2**

V1.3 feature and imbalance experiments did not justify replacement.

## 15. Intended use

- Offline Telco-like CRM churn ranking research
- Demonstrating a complete classical ML lifecycle with promotion discipline
- Capacity-style top-k evaluation on the frozen Telco holdout

## 16. Non-intended use

- Direct metric comparison with Behavior Model V2
- Probability fusion / stacking with KKBox scores
- Claiming full production-governance parity with Behavior V2
- Causal retention-effect claims

## 17. Known limitations

- Different dataset and population than Behavior V2
- Smaller sample than KKBox temporal track
- Governance maturity lower than Behavior V2
- Default 0.5 threshold is not a full utility-policy system
- No live production traffic or drift observations

## 18. Reproduction instructions

See `docs/portfolio/quick-start.md` (Profile section). Lightweight recompute of test metrics from frozen `model.joblib` + `churn_features_v1_1/test_features.parquet` must match `metrics.json`.

## 19. Artifact inventory

Governance inventory: `datasets/governance/profile_crm_model_v1_status/artifact_inventory.json`

Primary paths:

- `models/logistic-v1.2/`
- `datasets/features/churn_features_v1_1/`
- `reports/logistic_tuning_v1_2.md`
- `reports/imbalance_optimization_v1_3.md`
- `reports/logistic_v1_2_vs_v1_3.md`
- notebooks `02`–`09`

## 20. Scientific status

**`RESEARCH_COMPLETE`**

Profile / CRM Model V1 is scientifically complete and frozen at **logistic-v1.2**. It is a validated research/production candidate for the IBM Telco track, but it has **not** received the full production-governance handoff completed for Behavior Model V2.
