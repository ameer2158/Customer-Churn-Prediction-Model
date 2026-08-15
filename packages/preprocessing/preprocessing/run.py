from __future__ import annotations

from pathlib import Path

from preprocessing.config import PreprocessingConfig
from preprocessing.pipeline import PreprocessingPipelineV1


def run_preprocessing_v1(project_root: Path | None = None) -> None:
    root = project_root or Path.cwd()
    config = PreprocessingConfig.from_project_root(root)
    result = PreprocessingPipelineV1(config).run()
    print(f"Preprocessing V1 complete → {result.output_dir}")
    print(f"Raw checksum unchanged: {result.raw_checksum_before == result.raw_checksum_after}")


if __name__ == "__main__":
    run_preprocessing_v1()
