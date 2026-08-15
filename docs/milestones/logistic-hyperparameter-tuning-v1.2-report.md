# Logistic Hyperparameter Tuning V1.2 — Report

**Status:** Complete  
**Decision:** **Promote `models/logistic-v1.2/`**  
**Baseline preserved:** `models/logistic-v1.1/` (immutable)

---

## Summary

864 compatible logistic candidates searched on **train+validation only** (5-fold stratified CV, PR-AUC primary). Best configuration beat V1.1 by **+0.0037** CV PR-AUC (above 0.003 practical threshold). Single held-out **test** evaluation after selection.

---

## Best configuration (V1.2)

| Parameter | Value |
|-----------|-------|
| Penalty | elasticnet |
| C | 0.1 |
| l1_ratio | 0.75 |
| Solver | saga |
| Class weight | None |
| Scaling | continuous features only (inside CV folds) |
| Non-zero coefficients | 29 |

---

## Comparison vs V1.1

| Metric | V1.1 | V1.2 | Verdict |
|--------|------|------|---------|
| Mean CV PR-AUC | 0.6674 | **0.6711** | improved |
| CV PR-AUC std | 0.0111 | **0.0100** | improved (lower variance) |
| Test PR-AUC | 0.6796 | **0.6817** | improved |
| Top-20% test precision | 0.684 | **0.693** | improved |
| Top-20% test recall | 0.518 | **0.525** | improved |

Calibration: **native** probabilities retained (sigmoid not required on tuned model).

---

## Run

```bash
pip install -e ".[dev]"
python -m model_optimization.run   # ~15–30 min for full 864-candidate grid
pytest packages/model_optimization/tests -q
```

**Notebook:** `research/notebooks/07_logistic_hyperparameter_tuning_v1_2.ipynb`

**Reports:** `reports/logistic_tuning_v1_2.{json,md}`, `plots/logistic_tuning_*.png`

Grid results cached at `models/experiments/logistic-tuning-v1.2/grid_search_rows_cache.joblib` for fast re-finalization.

---

## Recommendation

Use **`logistic-v1.2`** as the production candidate for the next service milestone; keep **`logistic-v1.1`** as the documented hardening baseline.
