from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_weight_vs_pr_auc(df: pd.DataFrame, baseline: float, path: Path) -> None:
    ordered = df.sort_values("mean_pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(ordered["class_weight_label"], ordered["mean_pr_auc"], xerr=ordered["std_pr_auc"], capsize=3)
    ax.axvline(baseline, color="#C44E52", linestyle="--", label=f"V1.2 baseline ({baseline:.4f})")
    ax.set_xlabel("Mean CV PR-AUC")
    ax.set_title("Class Weight vs CV PR-AUC")
    ax.legend()
    _save(fig, path)


def plot_class_weight_vs_precision(df: pd.DataFrame, path: Path) -> None:
    ordered = df.sort_values("oof_top20_precision", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(ordered["class_weight_label"], ordered["oof_top20_precision"], color="#4C72B0")
    ax.set_xlabel("OOF Top-20% Precision")
    ax.set_title("Class Weight vs Top-20% Precision (CV out-of-fold)")
    _save(fig, path)


def plot_class_weight_vs_recall(df: pd.DataFrame, path: Path) -> None:
    ordered = df.sort_values("oof_top20_recall", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(ordered["class_weight_label"], ordered["oof_top20_recall"], color="#55A868")
    ax.set_xlabel("OOF Top-20% Recall")
    ax.set_title("Class Weight vs Top-20% Recall (CV out-of-fold)")
    _save(fig, path)


def plot_class_weight_tradeoff(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        df["oof_top20_recall"],
        df["oof_top20_precision"],
        s=120,
        c=df["mean_pr_auc"],
        cmap="viridis",
        edgecolors="black",
    )
    for _, row in df.iterrows():
        ax.annotate(row["class_weight_label"], (row["oof_top20_recall"], row["oof_top20_precision"]), fontsize=8)
    ax.set_xlabel("OOF Top-20% Recall")
    ax.set_ylabel("OOF Top-20% Precision")
    ax.set_title("Class Weight Trade-off (color = mean CV PR-AUC)")
    cbar = fig.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("Mean CV PR-AUC")
    _save(fig, path)


def generate_imbalance_plots(df: pd.DataFrame, baseline_cv: float, plots_dir: Path) -> dict[str, str]:
    paths = {
        "class_weight_vs_pr_auc": plots_dir / "class_weight_vs_pr_auc.png",
        "class_weight_vs_precision": plots_dir / "class_weight_vs_precision.png",
        "class_weight_vs_recall": plots_dir / "class_weight_vs_recall.png",
        "class_weight_tradeoff": plots_dir / "class_weight_tradeoff.png",
    }
    plot_class_weight_vs_pr_auc(df, baseline_cv, paths["class_weight_vs_pr_auc"])
    plot_class_weight_vs_precision(df, paths["class_weight_vs_precision"])
    plot_class_weight_vs_recall(df, paths["class_weight_vs_recall"])
    plot_class_weight_tradeoff(df, paths["class_weight_tradeoff"])
    return {k: str(v) for k, v in paths.items()}
