#!/usr/bin/env python3
"""Fine-tune Spark-TTS on a Hugging Face speech dataset."""

import argparse
import logging
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch

from spark_tts.core.model_loader import (
    add_spark_source_to_path,
    download_model_snapshot,
    load_llm,
    prepare_spark_source,
)
from spark_tts.core.tokenizer_loader import load_bicodec
from spark_tts.data.dataset_loader import prepare_dataset
from spark_tts.inference.audio_export import save_audio
from spark_tts.inference.generator import generate_speech_from_text
from spark_tts.training.trainer import train_model
from spark_tts.training.training_config import ProjectPaths, load_config
from spark_tts.utils.logging import setup_logging
from spark_tts.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto' (default), 'none', or an explicit checkpoint directory.",
    )
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--inference-text")
    parser.add_argument("--max-new-audio-tokens", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    config = load_config(args.config)
    paths = ProjectPaths(config.paths)
    paths.create_directories()
    setup_logging(paths.logs / "training.log")
    set_seed(config.training.seed)

    logger = logging.getLogger("spark_tts.train")
    logger.info("Output root: %s", paths.root)
    logger.info("CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))

    prepare_spark_source(paths.spark_source, config.model.source_repository)
    add_spark_source_to_path(paths.spark_source)
    download_model_snapshot(config.model.repository, paths.model_cache)
    audio_tokenizer, normalize = load_bicodec(paths.model_cache)
    model, tokenizer = load_llm(
        config.model.repository,
        paths.model_cache,
        config.model.sequence_length,
        download_snapshot=False,
    )
    dataset = prepare_dataset(
        audio_tokenizer,
        normalize,
        config.dataset.repository,
        config.dataset.name,
        config.dataset.train_split,
        config.dataset.num_proc,
        source_split=config.dataset.train_split,
        validation_fraction=config.dataset.validation_fraction,
        test_fraction=config.dataset.test_fraction,
        seed=config.training.seed,
        offload_tokenizer=False,
    )
    evaluation_dataset = prepare_dataset(
        audio_tokenizer,
        normalize,
        config.dataset.repository,
        config.dataset.name,
        config.dataset.evaluation_split,
        config.dataset.num_proc,
        source_split=config.dataset.train_split,
        validation_fraction=config.dataset.validation_fraction,
        test_fraction=config.dataset.test_fraction,
        seed=config.training.seed,
    )
    trainer = train_model(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        config=config.training,
        sequence_length=config.model.sequence_length,
        output_dir=paths.latest_checkpoints,
        logging_dir=paths.logs,
        metrics_path=paths.training_metrics / "metrics.jsonl",
        final_model_dir=paths.finetuned_model,
        final_metrics_path=paths.training_metrics / "training_metrics.json",
        resume=args.resume,
        evaluation_dataset=evaluation_dataset,
    )

    if not args.skip_inference:
        from unsloth import FastModel

        FastModel.for_inference(trainer.model)
        waveform = generate_speech_from_text(
            args.inference_text or config.inference.sample_text,
            trainer.model,
            tokenizer,
            audio_tokenizer,
            temperature=config.inference.temperature,
            top_k=config.inference.top_k,
            top_p=config.inference.top_p,
            max_new_audio_tokens=(
                args.max_new_audio_tokens or config.inference.max_new_audio_tokens
            ),
        )
        if waveform.size:
            output_path = paths.generated_audio / "training_sample.wav"
            sample_rate = int(audio_tokenizer.config.get("sample_rate", 16000))
            save_audio(waveform, sample_rate, output_path)
            logger.info("Generated sample saved to %s", output_path)
        else:
            logger.warning("Inference did not produce a waveform; no WAV file was written.")
    logger.info("All requested work completed.")


if __name__ == "__main__":
    main()
