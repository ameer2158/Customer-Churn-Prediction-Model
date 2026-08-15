from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from feature_engineering_v1_3.config import FeatureEngineeringV13Config


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_family_cv_comparison(ablation: dict[str, Any], config: FeatureEngineeringV13Config) -> Path:
    _ensure_dir(config.plots_dir)
    families = ablation["families"]
    names = list(families.keys())
    means = [families[f]["mean_pr_auc"] for f in names]
    stds = [families[f]["std_pr_auc"] for f in names]
    baseline = ablation["baseline_cv_pr_auc"]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=4, color="#4C72B0", alpha=0.85)
    ax.axhline(baseline, color="#C44E52", linestyle="--", label=f"V1.2 baseline ({baseline:.4f})")
    ax.axhline(baseline + 0.002, color="#55A868", linestyle=":", label="Promotion threshold (+0.002)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel("Mean CV PR-AUC")
    ax.set_title("Feature Family CV Comparison — V1.3")
    ax.legend()
    fig.tight_layout()
    out = config.plots_dir / "feature_family_cv_comparison_v1_3.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_feature_selection_stability(selection: dict[str, Any], config: FeatureEngineeringV13Config) -> Path:
    _ensure_dir(config.plots_dir)
    per_feature = selection.get("per_feature_decisions") or selection.get("per_feature") or []
    family_rows = selection.get("family_decisions") or []

    if per_feature:
        df = pd.DataFrame(per_feature).sort_values("gain_vs_baseline", ascending=True)
        label_col = "feature"
        title = "Feature Selection Stability — V1.3 (per-feature)"
        colors = ["#55A868" if a else "#C44E52" for a in df.get("accepted", [True] * len(df))]
    elif family_rows:
        df = pd.DataFrame(family_rows).sort_values("gain_vs_baseline", ascending=True)
        label_col = "family"
        title = "Feature Family CV Gain vs V1.2 Baseline (none met +0.002 threshold)"
        colors = ["#55A868" if a else "#C44E52" for a in df["accepted"]]
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No selection results available", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        out = config.plots_dir / "feature_selection_stability_v1_3.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    threshold = float(selection.get("min_required_gain", 0.002))
    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.35)))
    ax.barh(df[label_col], df["gain_vs_baseline"], color=colors)
    ax.axvline(threshold, color="black", linestyle="--", label=f"+{threshold:.3f} promotion threshold")
    ax.axvline(0.0, color="gray", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Mean CV PR-AUC gain vs V1.2 baseline (0.6711)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    out = config.plots_dir / "feature_selection_stability_v1_3.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pr_curve_comparison(
    y_true: np.ndarray,
    proba_v12: np.ndarray,
    proba_v13: np.ndarray,
    config: FeatureEngineeringV13Config,
) -> Path:
    from sklearn.metrics import precision_recall_curve

    _ensure_dir(config.plots_dir)
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, proba, color in [
        ("V1.2", proba_v12, "#4C72B0"),
        ("V1.3", proba_v13, "#55A868"),
    ]:
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ax.plot(recall, precision, label=label, color=color, linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Test PR Curve — V1.2 vs V1.3")
    ax.legend()
    fig.tight_layout()
    out = config.plots_dir / "v1_2_vs_v1_3_pr_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_metric_comparison(comparison: dict[str, Any], config: FeatureEngineeringV13Config) -> Path:
    _ensure_dir(config.plots_dir)
    metrics = ["pr_auc", "roc_auc", "precision", "recall", "f1", "brier_score"]
    v12 = comparison["v1_2"]["test_metrics"]
    v13 = comparison["v1_3"]["test_metrics"]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [v12[m] for m in metrics], width, label="V1.2", color="#4C72B0")
    ax.bar(x + width / 2, [v13[m] for m in metrics], width, label="V1.3", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=20)
    ax.set_title("Test Metrics — V1.2 vs V1.3")
    ax.legend()
    fig.tight_layout()
    out = config.plots_dir / "v1_2_vs_v1_3_metric_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_top_coefficients(
    feature_names: list[str],
    coefficients: np.ndarray,
    config: FeatureEngineeringV13Config,
    top_n: int = 20,
) -> Path:
    _ensure_dir(config.plots_dir)
    order = np.argsort(np.abs(coefficients))[-top_n:]
    names = [feature_names[i] for i in order]
    vals = coefficients[order]
    colors = ["#55A868" if v >= 0 else "#C44E52" for v in vals]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient")
    ax.set_title(f"Top {top_n} V1.3 Logistic Coefficients")
    fig.tight_layout()
    out = config.plots_dir / "v1_3_top_coefficients.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_family_contributions(ablation: dict[str, Any], config: FeatureEngineeringV13Config) -> Path:
    _ensure_dir(config.plots_dir)
    families = {
        k: v["gain_vs_baseline"]
        for k, v in ablation["families"].items()
        if k not in ("baseline_v11", "all_approved", "selected_v13")
    }
    names = list(families.keys())
    gains = [families[n] for n in names]
    colors = ["#55A868" if g >= 0 else "#C44E52" for g in gains]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, gains, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(0.002, color="#4C72B0", linestyle="--", label="+0.002 promotion gain")
    ax.set_ylabel("Mean CV PR-AUC gain vs V1.2 baseline")
    ax.set_title("V1.3 Feature Family Contributions")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    out = config.plots_dir / "v1_3_feature_family_contributions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
