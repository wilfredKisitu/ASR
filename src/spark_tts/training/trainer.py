"""TRL SFT trainer setup and training orchestration."""

import inspect
import json
import logging
from pathlib import Path
from typing import Any

from trl import SFTTrainer

from spark_tts.training.callbacks import ProgressLogCallback
from spark_tts.training.checkpoint_manager import resolve_resume_checkpoint
from spark_tts.training.optimizer import make_sft_config
from spark_tts.training.training_config import TrainingConfig

logger = logging.getLogger(__name__)


def make_trainer(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    config: TrainingConfig,
    sequence_length: int,
    output_dir: Path,
    logging_dir: Path,
    metrics_path: Path,
    evaluation_dataset: Any | None = None,
) -> SFTTrainer:
    sft_config = make_sft_config(config, sequence_length, output_dir, logging_dir)
    trainer_params = inspect.signature(SFTTrainer).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": dataset,
        "args": sft_config,
        "dataset_text_field": "text",
        "callbacks": [ProgressLogCallback(metrics_path)],
    }
    if evaluation_dataset is not None:
        kwargs["eval_dataset"] = evaluation_dataset
    if "processing_class" in trainer_params:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    if "max_seq_length" in trainer_params:
        kwargs["max_seq_length"] = sequence_length
    elif (
        "max_length" in trainer_params
        and "max_length" not in inspect.signature(type(sft_config)).parameters
    ):
        kwargs["max_length"] = sequence_length
    if "packing" in trainer_params:
        kwargs["packing"] = False
    return SFTTrainer(**kwargs)


def train_model(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    config: TrainingConfig,
    sequence_length: int,
    output_dir: Path,
    logging_dir: Path,
    metrics_path: Path,
    final_model_dir: Path,
    final_metrics_path: Path,
    resume: str,
    evaluation_dataset: Any | None = None,
) -> SFTTrainer:
    trainer = make_trainer(
        model,
        tokenizer,
        dataset,
        config,
        sequence_length,
        output_dir,
        logging_dir,
        metrics_path,
        evaluation_dataset=evaluation_dataset,
    )
    checkpoint = resolve_resume_checkpoint(resume, output_dir)
    logger.info(
        "Resuming training from %s" if checkpoint else "Starting a new training run.",
        *([checkpoint] if checkpoint else []),
    )
    stats = trainer.train(resume_from_checkpoint=checkpoint)
    logger.info("Training completed. Trainer stats: %s", stats.metrics)
    final_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    trainer.save_state()
    final_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with final_metrics_path.open("w", encoding="utf-8") as file:
        json.dump(stats.metrics, file, indent=2, default=float)
    logger.info("Final model and tokenizer saved to %s", final_model_dir)
    return trainer
