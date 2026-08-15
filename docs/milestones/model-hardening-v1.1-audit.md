# Model Hardening V1.1 — Audit

## Issue 1 — Incomplete inference contract (V1)

- **Symptom:** Missing `positive_class`, alias `feature_columns` empty in some consumers; ordering implicit.
- **Root cause:** `build_inference_contract()` only wrote `feature_names` without class semantics or strict order policy.
- **Affected artifacts:** `models/logistic/inference_contract.json` (baseline frozen).
- **Fix:** New complete contract on `models/logistic-v1.1/inference_contract.json`.
- **Retrain required:** No for baseline; yes for V1.1 model path.
- **Backward compatibility:** V1 contract unchanged; V1.1 adds parallel contract.

## Issue 2 — Duplicate / redundant features

- **Root cause:** Engineered mirrors of one-hot columns and proxy duplicates (`historical_revenue_proxy` = `total_charges`).
- **Evidence:** 13 exact duplicate pairs in V1 train matrix.
- **Fix:** Documented removals in `feature_migration_v1_to_v1_1.json` and V1.1 feature parquets.
- **Retrain required:** Yes for V1.1 model.

## Issue 3 — addon_adoption_ratio implementation

- **Root cause:** V1 divides addon_count by has_internet_service (0/1), not by 6 addon slots.
- **Observed max:** 6.0 (invalid vs [0,1]).
- **Fix:** `addon_count / 6` clipped to [0,1] in V1.1 migration.
- **Retrain required:** Yes.

## Issue 4 — Multicollinearity

- **Root cause:** Duplicate features inflate VIF and flip coefficient signs.
- **Fix:** Remove exact duplicates; report VIF in redundancy audit.
- **Retrain required:** Yes.

## Issue 5 — Logistic vs RF on single validation split

- **V1.1 CV logistic PR-AUC:** 0.6674 ± 0.0111
- **V1.1 CV random forest PR-AUC:** 0.6224 ± 0.0051
- **Fix:** 5-fold CV on train+val; test held out.

## Issue 6 — Explainability confusion

- **Root cause:** Duplicate features appear as separate drivers; causal phrasing risk.
- **Fix:** Deduped V1.1 features, grouped labels, logit reconstruction checks.

## Issue 7 — Operational threshold capacity

- **Root cause:** Business-utility threshold (~0.24) flags ~59% of validation customers.
- **Fix:** `threshold-policy-v1.1.0` with top-N% capacity policies (5/10/20/30%).
- **Baseline V1 threshold policy:** not overwritten.

