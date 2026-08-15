# Threshold, Calibration & Explainability V1 — Report

**Status:** Complete  
**Production model:** Logistic Regression (`models/logistic/`, immutable Model Training V1 core)  
**Packages:** `packages/decision_policy/`, `packages/explainability/`  

---

## Summary

Validation-only threshold optimization with documented business trade-offs, calibration comparison (native / sigmoid / isotonic with train-fit, val-eval), and logistic explainability (coefficients, odds ratios, SHAP LinearExplainer with coefficient fallback). No GPT, API, GUI, or model retraining.

---

## Threshold (validation only)

| Selection (production) | Method | Threshold |
|------------------------|--------|-----------|
| **Primary** | `business_utility` | **0.24** |

Also reported: max F1, target recall 80%, baseline 0.5 (see `reports/threshold_analysis.md`).

**Trade-off:** Business utility penalizes missed churners (FN×5) more than false alarms (FP×1), so the optimal threshold is **lower** than 0.5 and flags more customers. Max-F1 and recall targets sit between utility and baseline depending on precision/recall balance.

**Artifacts:** `models/logistic/threshold_policy.json`, `reports/threshold_analysis.{json,md}`, `plots/threshold_*.png`

Test set was **not** used for threshold selection.

---

## Calibration

| Method | Validation ECE (approx.) | Decision |
|--------|--------------------------|----------|
| native | ~0.138 | — |
| **sigmoid** | lowest among candidates | **Selected** |
| isotonic | evaluated | not selected if discrimination drops |

Sigmoid Platt scaling was **fit on train** predictions and evaluated on **validation**. Selected because it improved validation ECE without material PR-AUC loss. Calibrator: `models/logistic/calibration/sigmoid_calibrator.joblib`, policy: `models/logistic/calibration_policy.json`.

Threshold optimization uses **native** model probabilities from the frozen `model.joblib` (standard for ranking); calibrator is documented for downstream probability reporting if adopted.

---

## Explainability

- Global: `reports/global_explainability.{json,md}`, `plots/top_positive_features.png`, `plots/top_negative_features.png`, `plots/odds_ratios.png`
- Local examples: `reports/customer_explanations/{high_risk,medium_risk,low_risk,false_positive,false_negative}.json`
- **Risk bands:** `models/logistic/risk_policy.json` (quantiles among validation scores ≥ threshold)
- Language: model **association** only; `gender` and `senior_citizen` excluded from features and explanations

---

## Run & verify

```bash
pip install -e ".[dev]"
python -m decision_policy.run
pytest packages/preprocessing/tests packages/feature_engineering/tests \
  packages/model_training/tests packages/decision_policy/tests packages/explainability/tests -q
```

**Result:** 39 tests passed. Model Training V1 checksums (`model.joblib`, `metrics.json`, etc.) unchanged after milestone run.

**Notebook:** `research/notebooks/05_threshold_calibration_explainability_v1.ipynb`

---

## Next

GPT-assisted narrative, FastAPI inference, or GUI — not in V1 scope.
