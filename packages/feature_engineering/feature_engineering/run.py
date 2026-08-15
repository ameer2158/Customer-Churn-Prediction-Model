from __future__ import annotations

from pathlib import Path

from feature_engineering.config import FeatureEngineeringConfig
from feature_engineering.export import FeatureEngineeringPipelineV1


def run_feature_engineering_v1(project_root: Path | None = None) -> None:
    root = project_root or Path.cwd()
    config = FeatureEngineeringConfig.from_project_root(root)
    result = FeatureEngineeringPipelineV1(config).run()
    print(f"Feature Engineering V1 complete → {result['output_dir']}")


if __name__ == "__main__":
    run_feature_engineering_v1()
