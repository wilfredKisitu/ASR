#!/usr/bin/env python3
"""Evaluate a saved fine-tuned model on a dataset split."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spark_tts.core.model_loader import (
    add_spark_source_to_path,
    download_model_snapshot,
    load_finetuned_llm,
)
from spark_tts.core.tokenizer_loader import load_bicodec
from spark_tts.data.dataset_loader import prepare_dataset
from spark_tts.evaluation.evaluator import evaluate_model
from spark_tts.training.training_config import ProjectPaths, load_config
from spark_tts.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    parser.add_argument("--model-dir", help="Defaults to paths.finetuned_model in the config.")
    parser.add_argument("--split", help="Defaults to dataset.evaluation_split.")
    parser.add_argument("--output", help="Defaults to outputs/evaluation/metrics.yaml.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = ProjectPaths(config.paths)
    setup_logging(paths.logs / "evaluation.log")
    add_spark_source_to_path(paths.spark_source)

    download_model_snapshot(config.model.repository, paths.model_cache)
    audio_tokenizer, normalize = load_bicodec(paths.model_cache)
    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else paths.finetuned_model
    model, tokenizer = load_finetuned_llm(model_dir, config.model.sequence_length)
    dataset = prepare_dataset(
        audio_tokenizer,
        normalize,
        config.dataset.repository,
        config.dataset.name,
        args.split or config.dataset.evaluation_split,
        config.dataset.num_proc,
        source_split=config.dataset.train_split,
        validation_fraction=config.dataset.validation_fraction,
        test_fraction=config.dataset.test_fraction,
        seed=config.training.seed,
    )
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else paths.evaluation / "metrics.yaml"
    )
    evaluate_model(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        training_config=config.training,
        sequence_length=config.model.sequence_length,
        output_dir=paths.latest_checkpoints,
        logging_dir=paths.logs,
        metrics_path=output_path,
    )


if __name__ == "__main__":
    main()
