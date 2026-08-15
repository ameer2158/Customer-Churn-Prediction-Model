from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_hardening.config import FEATURE_SET_V1, HardeningConfig, TOTAL_POSSIBLE_ADDONS
from model_hardening.features_v1_1 import FEATURES_REMOVED_V1_1, feature_family, migrate_v1_frame_to_v1_1
from model_hardening.utils import write_json


def _exact_duplicate_pairs(cols: list[str], X: pd.DataFrame) -> list[dict[str, Any]]:
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            if np.allclose(X[a].values, X[b].values, rtol=0, atol=0, equal_nan=True):
                pairs.append({"feature_a": a, "feature_b": b, "relationship": "exact_duplicate"})
    return pairs


def _near_duplicate_pairs(cols: list[str], X: pd.DataFrame, threshold: float = 0.95) -> list[dict]:
    corr = X[cols].astype(float).corr().abs()
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            c = float(corr.loc[a, b])
            if c >= threshold and not np.allclose(X[a].values, X[b].values, equal_nan=True):
                pairs.append({"feature_a": a, "feature_b": b, "correlation": c})
    return pairs


def _compute_vif(X: pd.DataFrame, max_features: int = 40) -> list[dict]:
    cols = list(X.columns[:max_features])
    arr = X[cols].astype(float).values
    arr = arr - arr.mean(axis=0)
    vifs = []
    for j, name in enumerate(cols):
        y = arr[:, j]
        Xo = np.delete(arr, j, axis=1)
        if Xo.shape[1] == 0:
            vifs.append({"feature": name, "vif": 1.0})
            continue
        coef, _, _, _ = np.linalg.lstsq(Xo, y, rcond=None)
        pred = Xo @ coef
        ss_res = ((y - pred) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
        vif = 1 / (1 - min(r2, 0.9999))
        vifs.append({"feature": name, "vif": float(vif)})
    return sorted(vifs, key=lambda x: -x["vif"])


def classify_features(cols: list[str]) -> list[dict]:
    engineered_prefixes = (
        "is_",
        "risk_",
        "has_",
        "fiber_",
        "internet_",
        "monthly_charge_",
        "high_charge_",
        "addon_",
        "household_",
        "payment_friction",
        "contract_commitment",
        "tenure_",
        "historical_",
        "monthly_revenue",
    )
    rows = []
    for c in cols:
        if c in {"tenure", "monthly_charges", "total_charges", "total_charges_was_missing"}:
            kind = "raw"
        elif c in {"customer_id", "churn", "gender", "senior_citizen"}:
            kind = "passthrough"
        elif any(c.startswith(p) for p in engineered_prefixes) or c.endswith("_proxy"):
            kind = "engineered"
        elif "_" in c and any(
            c.startswith(p)
            for p in (
                "partner_",
                "dependents_",
                "phone_service_",
                "multiple_lines_",
                "internet_service_",
                "contract_",
                "paperless_billing_",
                "payment_method_",
            )
        ):
            kind = "raw"
        elif "interaction" in c:
            kind = "interaction"
        else:
            kind = "engineered"
        rows.append(
            {
                "feature": c,
                "classification": kind,
                "family": feature_family(c),
                "recommendation_v1_1": "remove" if c in {r["old_feature"] for r in FEATURES_REMOVED_V1_1} else "keep",
            }
        )
    return rows


def run_redundancy_audit(config: HardeningConfig) -> dict[str, Any]:
    train = pd.read_parquet(config.feature_set_v1_dir / "train_features.parquet")
    passthrough = {"customer_id", "churn", "gender", "senior_citizen"}
    cols = [c for c in train.columns if c not in passthrough]
    X = train[cols]
    addon_stats = {
        "min": float(train["addon_adoption_ratio"].min()),
        "max": float(train["addon_adoption_ratio"].max()),
        "expected_max": 1.0,
        "total_possible_addons": TOTAL_POSSIBLE_ADDONS,
        "bug": float(train["addon_adoption_ratio"].max()) > 1.0,
        "root_cause": "V1 divides addon_count by has_internet_service (0/1), not by 6 addon slots.",
    }
    payload = {
        "feature_set_version": FEATURE_SET_V1,
        "model_feature_count": len(cols),
        "exact_duplicate_pairs": _exact_duplicate_pairs(cols, X),
        "near_duplicate_pairs": _near_duplicate_pairs(cols, X),
        "correlation_matrix_note": "Full matrix stored as top absolute correlations in near_duplicate_pairs.",
        "variance_inflation_factors": _compute_vif(X.astype(float)),
        "feature_classifications": classify_features(cols),
        "addon_adoption_ratio_audit": addon_stats,
        "planned_removals_v1_1": FEATURES_REMOVED_V1_1,
    }
    write_json(config.reports_dir / "feature_redundancy_audit.json", payload)
    _write_redundancy_md(payload, config.reports_dir / "feature_redundancy_audit.md")
    return payload


def _write_redundancy_md(payload: dict, path: Path) -> None:
    lines = [
        "# Feature Redundancy Audit (V1 → V1.1)",
        "",
        f"**V1 model features:** {payload['model_feature_count']}",
        "",
        "## addon_adoption_ratio",
        "",
        f"- Observed range: [{payload['addon_adoption_ratio_audit']['min']}, {payload['addon_adundancy_audit']['max']}]"
        if False
        else f"- Observed range: [{payload['addon_adoption_ratio_audit']['min']}, {payload['addon_adoption_ratio_audit']['max']}]",
        f"- **Bug:** {payload['addon_adoption_ratio_audit']['root_cause']}",
        f"- **V1.1 fix:** `addon_count / {TOTAL_POSSIBLE_ADDONS}` clipped to [0, 1]",
        "",
        "## Exact duplicate pairs",
        "",
    ]
    for p in payload["exact_duplicate_pairs"]:
        lines.append(f"- `{p['feature_a']}` ↔ `{p['feature_b']}`")
    lines.extend(["", "## Planned V1.1 removals", ""])
    for r in payload["planned_removals_v1_1"]:
        lines.append(f"- **{r['old_feature']}** → keep `{r['retained_replacement']}` ({r['reason']})")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export_feature_set_v1_1(config: HardeningConfig) -> dict[str, Any]:
    v1_dir = config.feature_set_v1_dir
    out_dir = config.feature_set_v1_1_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_names: list[str] | None = None
    checksums = {}
    for split in ("train_features.parquet", "validation_features.parquet", "test_features.parquet"):
        df = pd.read_parquet(v1_dir / split)
        migrated = migrate_v1_frame_to_v1_1(df)
        migrated.to_parquet(out_dir / split, index=False)
        from model_hardening.utils import sha256_file

        checksums[split] = sha256_file(out_dir / split)
        passthrough = {"customer_id", "churn", "gender", "senior_citizen"}
        cols = [c for c in migrated.columns if c not in passthrough]
        if feature_names is None:
            feature_names = cols
        else:
            assert cols == feature_names, "Schema mismatch across splits"

    migration = {
        "from_version": FEATURE_SET_V1,
        "to_version": "churn-features-v1.1.0",
        "total_possible_addons": TOTAL_POSSIBLE_ADDONS,
        "addon_adoption_ratio_formula": "addon_count / total_possible_addons clipped to [0,1]",
        "removed_features": FEATURES_REMOVED_V1_1,
        "model_feature_names": feature_names,
        "model_feature_count": len(feature_names or []),
        "feature_order_persisted": True,
    }
    write_json(out_dir / "feature_migration_v1_to_v1_1.json", migration)
    schema = {
        "feature_set_version": "churn-features-v1.1.0",
        "model_feature_count": len(feature_names or []),
        "model_feature_names": feature_names,
        "lineage": "Derived from churn-features-v1.0.0 parquets with documented removals and ratio fix.",
    }
    write_json(out_dir / "feature_schema.json", schema)
    meta = {
        "feature_set_version": "churn-features-v1.1.0",
        "source_feature_set": FEATURE_SET_V1,
        "artifact_checksums": checksums,
    }
    write_json(out_dir / "feature_engineering_metadata.json", meta)
    return {"schema": schema, "migration": migration, "checksums": checksums}
