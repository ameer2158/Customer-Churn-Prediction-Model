from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_threshold_curves(rows: list[dict], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    t = [r["threshold"] for r in rows]
    plt.figure(figsize=(8, 5))
    plt.plot(t, [r["precision"] for r in rows], label="Precision")
    plt.plot(t, [r["recall"] for r in rows], label="Recall")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision / Recall vs Threshold (validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "threshold_precision_recall.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(t, [r["f1"] for r in rows], color="green")
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.title("F1 vs Threshold (validation)")
    plt.tight_layout()
    plt.savefig(plots_dir / "threshold_f1.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(t, [r["business_utility"] for r in rows], color="purple")
    plt.xlabel("Threshold")
    plt.ylabel("Business utility")
    plt.title("Business utility vs Threshold (validation)")
    plt.tight_layout()
    plt.savefig(plots_dir / "threshold_business_utility.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(t, [r["customers_flagged"] for r in rows], label="Flagged")
    plt.plot(t, [r["churners_detected"] for r in rows], label="Churners detected")
    plt.plot(t, [r["non_churners_incorrectly_flagged"] for r in rows], label="False positives")
    plt.xlabel("Threshold")
    plt.ylabel("Count")
    plt.title("Confusion trade-offs vs Threshold (validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "threshold_confusion_tradeoff.png")
    plt.close()
