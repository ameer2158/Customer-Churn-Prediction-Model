from __future__ import annotations

from typing import Any

from model_training.config import TrainingPlatformConfig
from model_training.utils import write_json


def build_comparison_reports(
    config: TrainingPlatformConfig,
    rows: list[dict[str, Any]],
    best_model: str,
) -> None:
    ranked = sorted(rows, key=lambda r: r["validation_metrics"]["pr_auc"], reverse=True)
    winner = next(r for r in ranked if r["algorithm"] == best_model)
    payload = {
        "primary_metric": config.primary_metric,
        "ranking_table": [
            {
                "rank": i + 1,
                "algorithm": r["algorithm"],
                "validation_pr_auc": r["validation_metrics"]["pr_auc"],
                "validation_roc_auc": r["validation_metrics"]["roc_auc"],
                "test_pr_auc": r["test_metrics"]["pr_auc"],
                "training_seconds": r["training_seconds"],
                "prediction_latency_ms": r["prediction_latency_ms"],
            }
            for i, r in enumerate(ranked)
        ],
        "winner": best_model,
        "winner_pros": [
            f"Highest validation {config.primary_metric}",
            f"Test PR-AUC={winner['test_metrics']['pr_auc']:.4f}",
        ],
        "winner_cons": ["No hyperparameter tuning in V1", "No SHAP explainability yet"],
    }
    write_json(config.reports_dir / "model_comparison.json", payload)

    md_lines = [
        "# Model Comparison — Training Platform V1",
        "",
        f"**Primary metric:** {config.primary_metric}",
        f"**Best model:** `{best_model}`",
        "",
        "| Rank | Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Train time (s) | Latency (ms) |",
        "|------|-------|------------|-------------|-------------|----------------|--------------|",
    ]
    for i, r in enumerate(ranked):
        vm = r["validation_metrics"]
        tm = r["test_metrics"]
        md_lines.append(
            f"| {i+1} | {r['algorithm']} | {vm['pr_auc']:.4f} | {vm['roc_auc']:.4f} | "
            f"{tm['pr_auc']:.4f} | {r['training_seconds']:.2f} | {r['prediction_latency_ms']:.3f} |"
        )
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    (config.reports_dir / "model_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
