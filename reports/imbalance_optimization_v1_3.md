# Imbalance Optimization V1.3

**Recommendation:** Preserve logistic-v1.2; imbalance optimization did not justify replacement.
**Promoted:** False

## Objective

Evaluate class imbalance strategies with fixed Logistic V1.2 hyperparameters and V1.1 features.

- Baseline CV PR-AUC (V1.2, class_weight=None): **0.6711**
- Selected strategy: `none`
- Selected CV PR-AUC: **0.6711**

## CV results (all strategies)

| class_weight | mean PR-AUC | gain vs V1.2 | OOF top-20% P | OOF top-20% R | promoted eligible |
|--------------|-------------|--------------|---------------|---------------|-------------------|
| none | 0.6711 | +0.0000 | 0.674 | 0.508 | False |
| pos_1.25 | 0.6709 | -0.0002 | 0.674 | 0.508 | False |
| pos_1.5 | 0.6707 | -0.0004 | 0.674 | 0.508 | False |
| pos_2 | 0.6702 | -0.0009 | 0.673 | 0.507 | False |
| pos_2.5 | 0.6700 | -0.0012 | 0.672 | 0.507 | False |
| balanced | 0.6699 | -0.0012 | 0.673 | 0.507 | False |
| pos_3 | 0.6695 | -0.0016 | 0.674 | 0.508 | False |
| pos_4 | 0.6690 | -0.0021 | 0.670 | 0.505 | False |

## Test comparison (single evaluation)

- Test PR-AUC: V1.2=0.6817 → candidate=0.6817
- Top-20% precision: V1.2=0.693 → candidate=0.693
- Top-20% recall: V1.2=0.525 → candidate=0.525

## Rationale

Selected `none` with CV PR-AUC 0.6711 (gain +0.0000 vs V1.2). No strategy met all promotion guardrails; preserving logistic-v1.2 as production candidate.
