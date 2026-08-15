from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_calibration_comparison(summaries: list[dict], path: Path) -> None:
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for s in summaries:
        curve = s["calibration_curve"]
        plt.plot(
            curve["mean_predicted"],
            curve["fraction_positive"],
            marker="o",
            label=f"{s['method']} (ECE={s['expected_calibration_error']:.3f})",
        )
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title("Calibration curves (validation)")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def plot_probability_distribution(
    y_proba: np.ndarray,
    y_true: np.ndarray,
    path: Path,
) -> None:
    y_proba = np.asarray(y_proba)
    y_true = np.asarray(y_true)
    plt.figure(figsize=(8, 5))
    plt.hist(y_proba[y_true == 0], bins=30, alpha=0.6, label="Non-churn", density=True)
    plt.hist(y_proba[y_true == 1], bins=30, alpha=0.6, label="Churn", density=True)
    plt.xlabel("Predicted churn probability")
    plt.ylabel("Density")
    plt.title("Validation probability distribution (native logistic)")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()
