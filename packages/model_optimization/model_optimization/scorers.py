from __future__ import annotations

from sklearn.metrics import make_scorer, average_precision_score


def pr_auc_scorer():
    return make_scorer(average_precision_score, response_method="predict_proba")
