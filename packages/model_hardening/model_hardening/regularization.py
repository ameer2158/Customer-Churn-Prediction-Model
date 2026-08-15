from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_hardening.config import HardeningConfig
from model_hardening.cross_validation import load_train_val_frames


def compare_regularized_logistic(config: HardeningConfig) -> dict[str, Any]:
    train, val, names = load_train_val_frames(config)
    import pandas as pd

    X = pd.concat([train, val], ignore_index=True)[names]
    y = pd.concat([train, val], ignore_index=True)[config.target_column].astype(int).values

    candidates = [
        {"penalty": "l2", "C": 1.0, "solver": "lbfgs", "class_weight": "balanced"},
        {"penalty": "l2", "C": 0.1, "solver": "lbfgs", "class_weight": "balanced"},
        {"penalty": "l1", "C": 1.0, "solver": "liblinear", "class_weight": "balanced"},
        {"penalty": "l1", "C": 0.1, "solver": "liblinear", "class_weight": "balanced"},
        {
            "penalty": "elasticnet",
            "C": 1.0,
            "solver": "saga",
            "l1_ratio": 0.5,
            "class_weight": "balanced",
        },
    ]
    rows = []
    best = None
    best_score = -1.0
    for hp in candidates:
        clf_kwargs = {k: v for k, v in hp.items() if k != "l1_ratio"}
        if hp["penalty"] == "elasticnet":
            clf_kwargs["l1_ratio"] = hp["l1_ratio"]
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, random_state=config.random_state, **clf_kwargs)),
            ]
        )
        scores = cross_val_score(
            pipe,
            X,
            y,
            cv=config.cv_folds,
            scoring="average_precision",
            n_jobs=-1,
        )
        pipe.fit(X, y)
        coef = pipe.named_steps["clf"].coef_.ravel()
        nonzero = int(np.sum(np.abs(coef) > 1e-8))
        row = {
            "hyperparameters": hp,
            "mean_cv_pr_auc": float(scores.mean()),
            "std_cv_pr_auc": float(scores.std()),
            "nonzero_coefficients": nonzero,
            "coefficient_l1_norm": float(np.abs(coef).sum()),
        }
        rows.append(row)
        if row["mean_cv_pr_auc"] > best_score:
            best_score = row["mean_cv_pr_auc"]
            best = hp
    selected = min(
        [r for r in rows if r["mean_cv_pr_auc"] >= best_score - 0.001],
        key=lambda r: r["nonzero_coefficients"],
    )
    return {
        "candidates": rows,
        "selected_hyperparameters": selected["hyperparameters"],
        "selection_rule": "Highest CV PR-AUC; tie-break toward fewer non-zero coefficients.",
    }
