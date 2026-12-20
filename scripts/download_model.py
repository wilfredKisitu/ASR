#!/usr/bin/env python3
"""Download the configured Spark-TTS model and source repository."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spark_tts.core.model_loader import prepare_spark_source
from spark_tts.training.training_config import ProjectPaths, load_config
from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths(config.paths)
    paths.create_directories()
    snapshot_download(repo_id=config.model.repository, local_dir=str(paths.model_cache))
    prepare_spark_source(paths.spark_source, config.model.source_repository)


if __name__ == "__main__":
    main()
