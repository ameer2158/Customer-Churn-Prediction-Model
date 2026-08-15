from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_cv_pr_auc_top_candidates(df: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    top = df.head(top_n).copy()
    top["label"] = top.apply(
        lambda r: f"{r['penalty']}|C={r['C']}|{r['scale_mode']}|cw={r['class_weight']}"[:40],
        axis=1,
    )
    plt.figure(figsize=(10, 6))
    plt.barh(top["label"], top["mean_pr_auc"], xerr=top["std_pr_auc"], color="steelblue")
    plt.xlabel("Mean CV PR-AUC")
    plt.title("Top logistic tuning candidates (PR-AUC)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def plot_c_vs_pr_auc(df: pd.DataFrame, path: Path) -> None:
    agg = df.groupby("C", as_index=False)["mean_pr_auc"].mean()
    plt.figure(figsize=(7, 4))
    plt.plot(agg["C"], agg["mean_pr_auc"], marker="o")
    plt.xscale("log")
    plt.xlabel("C")
    plt.ylabel("Mean CV PR-AUC (avg over candidates)")
    plt.title("Regularization strength vs PR-AUC")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_regularization_comparison(df: pd.DataFrame, path: Path) -> None:
    agg = df.groupby("penalty")["mean_pr_auc"].agg(["mean", "std"]).reset_index()
    plt.figure(figsize=(6, 4))
    plt.bar(agg["penalty"], agg["mean"], yerr=agg["std"], capsize=4)
    plt.ylabel("Mean CV PR-AUC")
    plt.title("Penalty type comparison")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_class_weight_tradeoff(df: pd.DataFrame, path: Path) -> None:
    tmp = df.copy()
    tmp["cw"] = tmp["class_weight"].astype(str)
    agg = tmp.groupby("cw")["mean_pr_auc"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 4))
    agg.plot(kind="bar")
    plt.ylabel("Mean CV PR-AUC")
    plt.title("Class-weight strategy comparison")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_baseline_vs_tuned(baseline: float, tuned: float, path: Path) -> None:
    plt.figure(figsize=(5, 4))
    plt.bar(["V1.1 baseline", "V1.2 tuned"], [baseline, tuned], color=["gray", "green"])
    plt.ylabel("Mean CV PR-AUC")
    plt.title("Baseline vs tuned candidate")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_precision_recall_curve(y_true, y_proba, path: Path) -> None:
    from sklearn.metrics import precision_recall_curve, average_precision_score

    p, r, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(r, p, label=f"PR-AUC={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (test, tuned model)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_calibration_curve(summary: dict, path: Path) -> None:
    curve = summary["calibration_curve"]
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.plot(curve["mean_predicted"], curve["fraction_positive"], marker="o")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title(f"Calibration — {summary['method']}")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
