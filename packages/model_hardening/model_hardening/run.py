from __future__ import annotations

from pathlib import Path

from model_hardening.pipeline import run_model_hardening_v1_1


def main(project_root: Path | None = None) -> None:
    result = run_model_hardening_v1_1(project_root)
    print(
        f"Model Hardening V1.1 complete. Features={len(result['feature_names'])} "
        f"Val PR-AUC={result['metrics']['validation']['pr_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
