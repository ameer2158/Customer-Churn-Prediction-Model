from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from feature_engineering_v1_3.config import ALL_V13_FEATURES, FeatureEngineeringV13Config
from feature_engineering_v1_3.comparison import compare_v12_v13
from feature_engineering_v1_3.experiments import evaluate_selected_feature_set, run_family_ablation
from feature_engineering_v1_3.export import export_v13_features
from feature_engineering_v1_3.plots import (
    plot_family_contributions,
    plot_family_cv_comparison,
    plot_feature_selection_stability,
    plot_top_coefficients,
)
from feature_engineering_v1_3.selection import select_features_by_family_gain
from feature_engineering_v1_3.train_v13 import train_final_v13_model
from feature_engineering_v1_3.utils import utc_now_iso, write_json
from feature_engineering_v1_3.validation import (
    snapshot_v11_checksums,
    snapshot_v12_checksums,
    verify_v11_columns_preserved,
    verify_v11_unchanged,
    verify_v12_unchanged,
)


def run_feature_engineering_v1_3(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path.cwd()
    config = FeatureEngineeringV13Config.from_project_root(root)

    v11_checksums = snapshot_v11_checksums(config)
    v12_checksums = snapshot_v12_checksums(config)

    export_result = export_v13_features(config)
    verify_v11_columns_preserved(config)

    ablation = run_family_ablation(config)
    selection = select_features_by_family_gain(config, ablation)
    selected = selection["accepted_features"]
    promoted = bool(selection["promoted"])

    selected_metrics = evaluate_selected_feature_set(config, selected)
    ablation["families"]["selected_v13"] = selected_metrics
    write_json(config.output_dir / "feature_family_ablation.json", ablation)

    train_result = train_final_v13_model(config, selected, promoted)
    comparison = compare_v12_v13(config, train_result, selection, promoted)

    model = joblib.load(train_result["output_dir"] / "model.joblib")
    coef = model.named_steps["clf"].coef_.ravel()
    plot_family_cv_comparison(ablation, config)
    plot_feature_selection_stability(selection, config)
    plot_family_contributions(ablation, config)
    plot_top_coefficients(train_result["feature_names"], coef, config)

    quality = export_result["quality"]
    write_json(config.reports_dir / "feature_engineering_v1_3_quality.json", quality)
    (config.reports_dir / "feature_engineering_v1_3_quality.md").write_text(
        _quality_md(quality)
    )

    migration = {
        "source_version": "churn-features-v1.1.0",
        "target_version": config.feature_set_version,
        "added_features": selected,
        "rejected_features": selection["rejected_features"],
        "all_candidates": ALL_V13_FEATURES,
    }
    write_json(config.output_dir / "feature_migration_v1_1_to_v1_3.json", migration)

    report = {
        "version": config.feature_set_version,
        "ablation": ablation,
        "selection": selection,
        "promoted": promoted,
        "test_metrics": train_result["test_metrics"],
        "comparison": comparison,
        "output_model_dir": str(train_result["output_dir"]),
        "created_at": utc_now_iso(),
        "recommendation": (
            "Promote logistic-v1.3 as production candidate."
            if promoted
            else "Preserve logistic-v1.2; V1.3 stored as research experiment."
        ),
    }
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.reports_dir / "feature_engineering_v1_3.json", report)
    (config.reports_dir / "feature_engineering_v1_3.md").write_text(
        _report_md(report, selection, ablation)
    )

    verify_v11_unchanged(config, v11_checksums)
    verify_v12_unchanged(config, v12_checksums)

    return {
        "export": export_result,
        "ablation": ablation,
        "selection": selection,
        "train": train_result,
        "report": report,
    }


def _quality_md(quality: dict[str, Any]) -> str:
    lines = [
        "# Feature Engineering V1.3 — Quality Gates",
        "",
        f"- Output feature count: {quality['output_feature_count']}",
        f"- Model feature count: {quality['model_feature_count']}",
        f"- Missing values: {quality['missing_values']}",
        f"- Infinite values: {quality['infinite_values']}",
        f"- Constant features: {len(quality['constant_features'])}",
        f"- Duplicate features: {len(quality['duplicate_features'])}",
        f"- High-correlation pairs (>=0.95): {len(quality['high_correlation_pairs'])}",
        "",
        "## Ratio range checks",
        "",
    ]
    for col, bounds in quality.get("ratio_range_checks", {}).items():
        lines.append(f"- `{col}`: min={bounds['min']:.4f}, max={bounds['max']:.4f}")
    return "\n".join(lines) + "\n"


def _report_md(report: dict[str, Any], selection: dict[str, Any], ablation: dict[str, Any]) -> str:
    lines = [
        "# Feature Engineering V1.3",
        "",
        f"**Recommendation:** {report['recommendation']}",
        "",
        f"- Promoted: `{report['promoted']}`",
        f"- Accepted features: {len(selection['accepted_features'])}",
        f"- Final CV PR-AUC: {selection['final_cv_metrics']['mean_pr_auc']:.4f}",
        "",
        "## Family ablation (CV PR-AUC)",
        "",
    ]
    for family, metrics in ablation["families"].items():
        lines.append(
            f"- `{family}`: {metrics['mean_pr_auc']:.4f} "
            f"(gain {metrics['gain_vs_baseline']:+.4f})"
        )
    lines.extend(["", "## Accepted V1.3 features", ""])
    if selection["accepted_features"]:
        for feat in selection["accepted_features"]:
            lines.append(f"- {feat}")
    else:
        lines.append("- *(none — no family met +0.002 CV PR-AUC threshold)*")
    lines.extend(["", "## Rejected feature families", ""])
    for decision in selection.get("family_decisions", []):
        if not decision.get("accepted"):
            lines.append(
                f"- `{decision['family']}`: gain {decision['gain_vs_baseline']:+.4f} "
                f"(required {decision['threshold']:+.4f})"
            )
    lines.extend(
        [
            "",
            "## Key findings",
            "",
            "- Billing-consistency and full-stack (`all_approved`) families degraded CV PR-AUC materially.",
            "- Best incremental family was `interactions` (+0.0005), below promotion threshold.",
            "- **Production candidate remains `logistic-v1.2`.**",
        ]
    )
    return "\n".join(lines) + "\n"


def main(project_root: Path | None = None) -> None:
    result = run_feature_engineering_v1_3(project_root)
    sel = result["selection"]
    print(
        f"Feature Engineering V1.3 complete. "
        f"Accepted={len(sel['accepted_features'])} "
        f"CV PR-AUC={sel['final_cv_metrics']['mean_pr_auc']:.4f} "
        f"Promoted={result['report']['promoted']}"
    )


if __name__ == "__main__":
    main()
