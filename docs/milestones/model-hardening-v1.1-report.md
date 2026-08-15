# Model Hardening V1.1 — Milestone Report

**Status:** Complete  
**Candidate model:** `models/logistic-v1.1/`  
**Feature set:** `churn-features-v1.1.0` (`datasets/features/churn_features_v1_1/`)  
**Baseline preserved:** `models/logistic/`, `churn-features-v1.0.0`  

---

## Summary

Audited seven known V1 issues, fixed `addon_adoption_ratio`, removed 11 exact-duplicate features (78 → **67** model columns), retrained regularized logistic on V1.1 features, validated stability with 5-fold CV on train+val, rebuilt calibration/threshold/explainability artifacts under new version paths, and published a complete inference contract.

---

## Key fixes

| Issue | Resolution |
|-------|------------|
| Incomplete inference contract | `models/logistic-v1.1/inference_contract.json` with ordered features, `positive_class=1`, policies, checksums |
| Duplicate features | Removed per `feature_migration_v1_to_v1_1.json` |
| `addon_adoption_ratio` | Now `addon_count / 6` clipped to [0, 1] |
| Multicollinearity | Duplicates removed; VIF reported in redundancy audit |
| Single-split logistic win | CV comparison in `cross_validation_results.json` |
| Explainability confusion | Deduped features + logit reconstruction checks |
| Threshold capacity | `threshold-policy-v1.1.0` with top 5/10/20/30% policies |

---

## Run

```bash
pip install -e ".[dev]"
python -m model_hardening.run
pytest packages/model_hardening/tests -q
```

**Notebook:** `research/notebooks/06_model_hardening_v1_1.ipynb`  

**Audit:** `docs/milestones/model-hardening-v1.1-audit.md`  

---

## Recommendation

Deploy **logistic-v1.1** for service design with **top-20% capacity** threshold policy unless ops confirms higher intervention budget; keep V1 logistic as documented baseline.
