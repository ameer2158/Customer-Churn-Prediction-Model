from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(float)
    y_proba = np.asarray(y_proba)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_proba >= lo) & (y_proba < hi if i < n_bins - 1 else y_proba <= hi)
        if not mask.any():
            continue
        acc = y_true[mask].mean()
        conf = y_proba[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def calibration_slope_intercept(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_proba), 1e-6, 1 - 1e-6)
    logit_p = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    lr.fit(logit_p, y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def platt_sigmoid_calibrate(p_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    p = np.clip(p_train, 1e-6, 1 - 1e-6).reshape(-1, 1)
    logit = np.log(p / (1 - p))
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    lr.fit(logit, y_train)
    return lr


def apply_platt(lr: LogisticRegression, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6).reshape(-1, 1)
    logit = np.log(p / (1 - p))
    return np.clip(lr.predict_proba(logit)[:, 1], 0.0, 1.0)


def fit_isotonic(p_train: np.ndarray, y_train: np.ndarray) -> IsotonicRegression:
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    ir.fit(p_train, y_train)
    return ir


def summarize_calibration(name: str, y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy="uniform")
    slope, intercept = calibration_slope_intercept(y_true, y_proba)
    return {
        "method": name,
        "brier_score": float(brier_score_loss(y_true, y_proba)),
        "log_loss": float(log_loss(y_true, y_proba, labels=[0, 1])),
        "expected_calibration_error": expected_calibration_error(y_true, y_proba),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "calibration_curve": {
            "mean_predicted": prob_pred.tolist(),
            "fraction_positive": prob_true.tolist(),
        },
        "probability_summary": {
            "min": float(np.min(y_proba)),
            "max": float(np.max(y_proba)),
            "mean": float(np.mean(y_proba)),
            "std": float(np.std(y_proba)),
        },
    }


def select_calibration_method(
    summaries: list[dict[str, Any]],
    native_name: str = "native",
    tolerance: float = 0.01,
    native_ece_sufficient: float = 0.05,
) -> dict[str, Any]:
    native = next(s for s in summaries if s["method"] == native_name)
    best_ece = min(summaries, key=lambda s: s["expected_calibration_error"])
    if best_ece["method"] == native_name:
        return {
            "selected_method": native_name,
            "reason": "Native logistic probabilities had lowest validation ECE among candidates.",
            "native": native,
            "best_ece": best_ece,
        }
    ece_gain = native["expected_calibration_error"] - best_ece["expected_calibration_error"]
    if native["expected_calibration_error"] <= native_ece_sufficient and ece_gain < 0.01:
        return {
            "selected_method": native_name,
            "reason": (
                f"Native ECE ({native['expected_calibration_error']:.4f}) is already below "
                f"{native_ece_sufficient}; marginal gain from {best_ece['method']} is not material."
            ),
            "native": native,
            "best_ece": best_ece,
        }
    if best_ece["pr_auc"] < native["pr_auc"] - tolerance:
        return {
            "selected_method": native_name,
            "reason": (
                f"Alternative {best_ece['method']} improved ECE but reduced validation PR-AUC "
                f"beyond tolerance ({tolerance}); keeping native probabilities."
            ),
            "native": native,
            "best_ece": best_ece,
        }
    return {
        "selected_method": best_ece["method"],
        "reason": (
            f"{best_ece['method']} improved validation ECE without materially degrading PR-AUC."
        ),
        "native": native,
        "best_ece": best_ece,
    }
