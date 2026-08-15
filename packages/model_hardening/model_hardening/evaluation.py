from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from model_hardening.config import HardeningConfig
from model_hardening.utils import read_json, write_json


def _predict_top_percent(y_proba: np.ndarray, top_percent: float) -> np.ndarray:
    n = len(y_proba)
    k = max(1, int(np.ceil(n * top_percent)))
    order = np.argsort(-y_proba)
    y_pred = np.zeros(n, dtype=int)
    y_pred[order[:k]] = 1
    return y_pred


def compute_final_confusion_matrix(
    config: HardeningConfig,
    split: Literal["validation", "test"] = "validation",
) -> dict[str, Any]:
    model = joblib.load(config.models_v1_1_dir / "model.joblib")
    schema = read_json(config.feature_set_v1_1_dir / "feature_schema.json")
    feature_names = schema["model_feature_names"]
    threshold_policy = read_json(config.models_v1_1_dir / "threshold_policy.json")

    frame = pd.read_parquet(config.feature_set_v1_1_dir / f"{split}_features.parquet")
    y_true = frame[config.target_column].astype(int).values
    y_proba = model.predict_proba(frame[feature_names])[:, 1]

    top_percent = threshold_policy.get("top_percent", 0.2)
    y_pred = _predict_top_percent(y_proba, top_percent)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    return {
        "model": "logistic-v1.1",
        "feature_set_version": "churn-features-v1.1.0",
        "split": split,
        "policy_type": threshold_policy.get("policy_type", "top_percent_capacity"),
        "top_percent": top_percent,
        "effective_score_threshold": threshold_policy.get("effective_score_threshold"),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "labels": {"rows": ["actual_non_churn", "actual_churn"], "cols": ["pred_non_churn", "pred_churn"]},
        "counts": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "customers_flagged": int(tp + fp),
            "churners_detected": int(tp),
        },
        "metrics": {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        },
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def plot_confusion_matrix_heatmap(report: dict[str, Any], path: Path | None = None, show: bool = False) -> None:
    cm = np.array(report["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Stay", "Pred: Churn"])
    ax.set_yticklabels(["Actual: Stay", "Actual: Churn"])
    ax.set_title(
        f"Confusion matrix — {report['model']} ({report['split']}, top {report['top_percent']:.0%})"
    )
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, int(val), ha="center", va="center", color="black" if val < cm.max() / 2 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    if show:
        plt.show()
    else:
        plt.close(fig)


def export_final_confusion_matrices(config: HardeningConfig) -> dict[str, Any]:
    reports = {
        "validation": compute_final_confusion_matrix(config, "validation"),
        "test": compute_final_confusion_matrix(config, "test"),
    }
    write_json(config.models_v1_1_dir / "confusion_matrix_final.json", reports)
    plot_confusion_matrix_heatmap(reports["validation"], config.plots_dir / "confusion_matrix_v1_1_validation.png")
    plot_confusion_matrix_heatmap(reports["test"], config.plots_dir / "confusion_matrix_v1_1_test.png")
    return reports
