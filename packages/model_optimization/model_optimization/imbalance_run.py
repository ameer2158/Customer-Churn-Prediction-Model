from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from model_optimization.imbalance_config import (
    BASELINE_CV_PR_AUC,
    FEATURE_SET_V1_1,
    MODEL_VERSION_V1_3_IMBALANCE,
    ImbalanceConfig,
)
from model_optimization.imbalance_plots import generate_imbalance_plots
from model_optimization.imbalance_runner import run_imbalance_search
from model_optimization.imbalance_selection import (
    select_best_strategy,
    snapshot_v12_checksums,
    train_and_evaluate_final,
    verify_v12_unchanged,
)
from model_optimization.utils import utc_now_iso, write_json


def _serialize_class_weight(cw: Any) -> Any:
    if isinstance(cw, dict):
        return {str(k): v for k, v in cw.items()}
    return cw


def _report_md(report: dict[str, Any]) -> str:
    sel = report["selection"]
    cmp_ = report["comparison"]
    lines = [
        "# Imbalance Optimization V1.3",
        "",
        f"**Recommendation:** {report['recommendation']}",
        f"**Promoted:** {sel['promoted']}",
        "",
        "## Objective",
        "",
        "Evaluate class imbalance strategies with fixed Logistic V1.2 hyperparameters and V1.1 features.",
        "",
        f"- Baseline CV PR-AUC (V1.2, class_weight=None): **{BASELINE_CV_PR_AUC:.4f}**",
        f"- Selected strategy: `{sel['selected_class_weight_label']}`",
        f"- Selected CV PR-AUC: **{sel['selected_cv_metrics']['mean_pr_auc']:.4f}**",
        "",
        "## CV results (all strategies)",
        "",
        "| class_weight | mean PR-AUC | gain vs V1.2 | OOF top-20% P | OOF top-20% R | promoted eligible |",
        "|--------------|-------------|--------------|---------------|---------------|-------------------|",
    ]
    for d in sel["decisions"]:
        lines.append(
            f"| {d['class_weight_label']} | {d['mean_pr_auc']:.4f} | {d['gain_vs_v12']:+.4f} | "
            f"{d['oof_top20_precision']:.3f} | {d['oof_top20_recall']:.3f} | {d['promotion_eligible']} |"
        )
    lines.extend(
        [
            "",
            "## Test comparison (single evaluation)",
            "",
            f"- Test PR-AUC: V1.2={cmp_['test_pr_auc']['v1_2']:.4f} → candidate={cmp_['test_pr_auc']['v1_3_imbalance']:.4f}",
            f"- Top-20% precision: V1.2={cmp_['test_top20_precision']['v1_2']:.3f} → candidate={cmp_['test_top20_precision']['v1_3_imbalance']:.3f}",
            f"- Top-20% recall: V1.2={cmp_['test_top20_recall']['v1_2']:.3f} → candidate={cmp_['test_top20_recall']['v1_3_imbalance']:.3f}",
            "",
            "## Rationale",
            "",
            sel["rationale"],
        ]
    )
    return "\n".join(lines) + "\n"


def run_imbalance_optimization_v1_3(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path.cwd()
    config = ImbalanceConfig.from_project_root(root)
    v12_checksums = snapshot_v12_checksums(config)

    search = run_imbalance_search(config)
    selection = select_best_strategy(config, search["rows"])
    promoted = bool(selection["promoted"])
    selected_row = next(r for r in search["rows"] if r["class_weight_label"] == selection["selected_class_weight_label"])

    train_result = train_and_evaluate_final(
        config,
        selected_row,
        search["feature_names"],
        search["X"],
        search["y"],
        promoted,
    )

    plot_paths = generate_imbalance_plots(search["results_df"], BASELINE_CV_PR_AUC, config.plots_dir)

    config.reports_dir.mkdir(parents=True, exist_ok=True)
    search["results_df"].to_csv(config.reports_dir / "imbalance_optimization_v1_3_candidates.csv", index=False)

    serializable_rows = []
    for row in search["rows"]:
        serializable_rows.append(
            {
                **{k: v for k, v in row.items() if k not in ("pipeline_params", "fold_metrics")},
                "class_weight": _serialize_class_weight(row["class_weight"]),
                "fold_pr_auc": row["fold_pr_auc"],
            }
        )

    recommendation = (
        "Promote logistic-v1.3-imbalance as production candidate."
        if promoted
        else "Preserve logistic-v1.2; imbalance optimization did not justify replacement."
    )

    report = {
        "version": MODEL_VERSION_V1_3_IMBALANCE,
        "feature_set_version": FEATURE_SET_V1_1,
        "fixed_hyperparameters_except_class_weight": True,
        "baseline_model": "logistic-v1.2",
        "strategies_evaluated": len(search["rows"]),
        "cv_results": serializable_rows,
        "selection": selection,
        "comparison": train_result["comparison"],
        "test_metrics": train_result["test_metrics"],
        "plot_paths": plot_paths,
        "promoted": promoted,
        "recommendation": recommendation,
        "output_model_dir": str(train_result["output_dir"]),
        "created_at": utc_now_iso(),
    }
    write_json(config.reports_dir / "imbalance_optimization_v1_3.json", report)
    (config.reports_dir / "imbalance_optimization_v1_3.md").write_text(_report_md(report))

    write_json(
        config.output_model_dir / "cross_validation_results.json",
        {"candidates": serializable_rows, "selection": selection},
    )
    (config.output_model_dir / "model_card.md").write_text(
        f"# Logistic V1.3 Imbalance\n\nPromoted: {promoted}\n"
        f"Selected class_weight: {selection['selected_class_weight_label']}\n"
        f"CV PR-AUC: {selection['selected_cv_metrics']['mean_pr_auc']:.4f}\n"
    )

    verify_v12_unchanged(config, v12_checksums)
    return report


def main() -> None:
    report = run_imbalance_optimization_v1_3()
    print(
        f"Imbalance V1.3 complete. Promoted={report['promoted']} "
        f"Selected={report['selection']['selected_class_weight_label']} "
        f"CV PR-AUC={report['selection']['selected_cv_metrics']['mean_pr_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
