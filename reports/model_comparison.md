# Model Comparison — Training Platform V1

**Primary metric:** pr_auc
**Best model:** `logistic`

| Rank | Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Train time (s) | Latency (ms) |
|------|-------|------------|-------------|-------------|----------------|--------------|
| 1 | logistic | 0.6393 | 0.8365 | 0.6789 | 0.03 | 0.001 |
| 2 | random_forest | 0.6371 | 0.8287 | 0.6479 | 0.33 | 0.024 |
| 3 | xgboost | 0.6317 | 0.8254 | 0.6337 | 0.52 | 0.004 |
| 4 | dummy | 0.2666 | 0.5020 | 0.2568 | 0.00 | 0.000 |
