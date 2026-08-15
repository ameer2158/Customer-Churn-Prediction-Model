from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from decision_policy.model_loader import predict_proba
from decision_policy.risk_policy import risk_level_from_policy
from decision_policy.utils import utc_now_iso, write_json
from explainability.config import SENSITIVE_FEATURES, ExplainabilityConfig
from explainability.global_explanations import build_global_explainability
from explainability.local_explanations import explain_customer_coefficients
from explainability.model_loader import load_model_for_explainability
from explainability.shap_explainer import shap_contributions, shap_feature_contributions
from explainability.validation import assert_no_sensitive_features


def _plot_top_features(coef_records: list[dict], path: Path, ascending: bool, title: str) -> None:
    df = pd.DataFrame(coef_records).head(15)
    if ascending:
        df = df.sort_values("coefficient")
    else:
        df = df.sort_values("coefficient", ascending=False)
    labels = [r["readable_label"][:40] for r in df.to_dict("records")]
    plt.figure(figsize=(9, 6))
    plt.barh(labels, df["coefficient"].values)
    plt.xlabel("Coefficient (scaled features)")
    plt.title(title)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def _plot_odds_ratios(coef_records: list[dict], path: Path) -> None:
    df = pd.DataFrame(coef_records)
    top = df.nlargest(15, "abs_coefficient")
    labels = [r["readable_label"][:40] for r in top.to_dict("records")]
    plt.figure(figsize=(9, 6))
    plt.barh(labels, top["odds_ratio"].values)
    plt.xlabel("Odds ratio (exp(coef))")
    plt.title("Odds ratios — top |coefficient| features (association, not causal)")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def _write_global_md(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Global Explainability — V1",
        "",
        f"**Version:** `{payload['version']}`",
        "",
        "Coefficients describe **model association** on scaled inputs, not causal churn effects.",
        "",
        "## Top churn-increasing associations",
        "",
    ]
    for row in payload["top_churn_increasing"][:10]:
        lines.append(f"- `{row['feature']}` — coef {row['coefficient']:.4f}, OR {row['odds_ratio']:.3f}")
    lines.extend(["", "## Top churn-decreasing associations", ""])
    for row in payload["top_churn_decreasing"][:10]:
        lines.append(f"- `{row['feature']}` — coef {row['coefficient']:.4f}, OR {row['odds_ratio']:.3f}")
    lines.extend(["", "## Feature family |coefficient| share", ""])
    for fam, share in sorted(payload["feature_family_importance"].items(), key=lambda x: -x[1]):
        lines.append(f"- {fam}: {share:.2%}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _pick_example_customers(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    id_col: str,
) -> dict[str, pd.Series]:
    y_pred = (y_proba >= threshold).astype(int)
    idx_high = int(np.argmax(y_proba))
    idx_low = int(np.argmin(y_proba))
    flagged = np.where(y_proba >= threshold)[0]
    idx_medium = int(flagged[len(flagged) // 2]) if len(flagged) else idx_high
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
    return {
        "high_risk": val_df.iloc[idx_high],
        "medium_risk": val_df.iloc[idx_medium],
        "low_risk": val_df.iloc[idx_low],
        "false_positive": val_df.iloc[int(fp_idx[0])] if len(fp_idx) else val_df.iloc[idx_high],
        "false_negative": val_df.iloc[int(fn_idx[0])] if len(fn_idx) else val_df.iloc[idx_low],
    }


def run_explainability_v1(
    project_root: Path,
    decision_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = ExplainabilityConfig.from_project_root(project_root)
    bundle = load_model_for_explainability(project_root)
    assert_no_sensitive_features(bundle.feature_names)

    if decision_result is None:
        from decision_policy.pipeline import run_decision_policy_v1
        from decision_policy.config import DecisionPolicyConfig

        decision_result = run_decision_policy_v1(DecisionPolicyConfig.from_project_root(project_root))

    threshold = decision_result["threshold_policy"]["selected_threshold"]
    risk_policy = decision_result["risk_policy"]
    val_df = decision_result["validation_frame"]
    y_val = val_df[bundle.target_column].astype(int).values
    p_val = decision_result["validation_proba"]

    global_exp = build_global_explainability(
        bundle,
        config.version,
        config.model_version,
        config.feature_set_version,
    )
    payload = global_exp.to_dict()
    payload["explanation_method"] = config.explanation_method_primary
    payload["created_at"] = utc_now_iso()
    write_json(config.reports_dir / "global_explainability.json", payload)
    _write_global_md(payload, config.reports_dir / "global_explainability.md")

    _plot_top_features(
        payload["top_churn_increasing"],
        config.plots_dir / "top_positive_features.png",
        ascending=False,
        title="Top positive coefficients (increased risk association)",
    )
    _plot_top_features(
        payload["top_churn_decreasing"],
        config.plots_dir / "top_negative_features.png",
        ascending=True,
        title="Top negative coefficients (decreased risk association)",
    )
    _plot_odds_ratios(payload["coefficients"], config.plots_dir / "odds_ratios.png")

    shap_background = val_df[bundle.feature_names].head(200)
    examples = _pick_example_customers(val_df, y_val, p_val, threshold, bundle.id_column)
    config.customer_explanations_dir.mkdir(parents=True, exist_ok=True)
    saved_examples: dict[str, Any] = {}

    for label, row in examples.items():
        proba = float(predict_proba(bundle, row.to_frame().T)[0])
        risk = risk_level_from_policy(proba, risk_policy)
        explanation = explain_customer_coefficients(
            bundle, row, proba, threshold, risk, top_k=config.top_k
        )
        shap_vals = shap_contributions(bundle, row, background=shap_background)
        if shap_vals is not None:
            explanation.explanation_method = "shap_linear_with_coefficient_fallback"
            shap_pairs = shap_feature_contributions(
                bundle, row, top_k=config.top_k, background=shap_background
            )
            if shap_pairs:
                risk_d, prot_d = shap_pairs
                if risk_d:
                    explanation.top_risk_drivers = risk_d
                if prot_d:
                    explanation.top_protective_drivers = prot_d
        out_path = config.customer_explanations_dir / f"{label}.json"
        write_json(out_path, explanation.to_dict())
        saved_examples[label] = explanation.to_dict()

    assert_no_sensitive_features(bundle.feature_names)

    return {
        "global_explainability": payload,
        "customer_examples": saved_examples,
        "sensitive_features_verified_absent": sorted(SENSITIVE_FEATURES),
    }
