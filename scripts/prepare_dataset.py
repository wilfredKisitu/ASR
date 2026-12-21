#!/usr/bin/env python3
"""Tokenize the configured dataset and persist it to disk."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spark_tts.core.model_loader import (
    add_spark_source_to_path,
    download_model_snapshot,
    prepare_spark_source,
)
from spark_tts.core.tokenizer_loader import load_bicodec
from spark_tts.data.dataset_loader import prepare_dataset
from spark_tts.training.training_config import ProjectPaths, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    parser.add_argument("--split", help="Defaults to the configured training split.")
    parser.add_argument("--output", help="Defaults to outputs/tokenized_dataset.")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths(config.paths)
    paths.create_directories()
    prepare_spark_source(paths.spark_source, config.model.source_repository)
    add_spark_source_to_path(paths.spark_source)
    download_model_snapshot(config.model.repository, paths.model_cache)
    audio_tokenizer, normalize = load_bicodec(paths.model_cache)
    dataset = prepare_dataset(
        audio_tokenizer,
        normalize,
        config.dataset.repository,
        config.dataset.name,
        args.split or config.dataset.train_split,
        config.dataset.num_proc,
        source_split=config.dataset.train_split,
        validation_fraction=config.dataset.validation_fraction,
        test_fraction=config.dataset.test_fraction,
        seed=config.training.seed,
    )
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else paths.outputs / "tokenized_dataset"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output))


if __name__ == "__main__":
    main()
