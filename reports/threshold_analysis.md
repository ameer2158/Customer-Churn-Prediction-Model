# Threshold Analysis — Decision Policy V1

**Policy version:** `threshold-policy-v1.0.0`
**Selection method (production):** `business_utility`
**Selected threshold:** `0.2400`

## Why objectives differ

- **Max F1** balances precision and recall symmetrically; useful when false positives and false negatives are equally costly.
- **Business utility** weights missed churners heavily (FN cost 5× vs FP cost 1×) and rewards true positives; typically **lowers** the threshold vs 0.5.
- **Target recall (80%)** prioritizes catching churners even at the cost of more false alarms.
- **Baseline 0.5** assumes default sklearn decision rule; often suboptimal for imbalanced churn.

## Candidate thresholds (validation only)

| Method | Threshold | Precision | Recall | F1 | Utility | Flagged |
|--------|-----------|-----------|--------|----|---------|---------|
| max_f1 | 0.54 | 0.541 | 0.751 | 0.629 | 104 | 390 |
| business_utility | 0.24 | 0.410 | 0.915 | 0.566 | 281 | 627 |
| target_recall_80 | 0.05 | 0.304 | 0.989 | 0.466 | 184 | 913 |
| baseline_0_5 | 0.50 | 0.515 | 0.790 | 0.624 | 162 | 431 |

Test set was **not** used for threshold selection.
