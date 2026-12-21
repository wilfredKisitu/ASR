"""Trainer argument construction."""

import inspect
from typing import Any

from trl import SFTConfig

from spark_tts.training.training_config import TrainingConfig


def make_sft_config(
    config: TrainingConfig,
    sequence_length: int,
    output_dir,
    logging_dir,
) -> SFTConfig:
    kwargs: dict[str, Any] = {
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "warmup_steps": config.warmup_steps,
        "max_steps": config.max_steps,
        "learning_rate": config.learning_rate,
        "fp16": config.fp16,
        "bf16": config.bf16,
        "logging_steps": config.logging_steps,
        "optim": config.optimizer,
        "weight_decay": config.weight_decay,
        "lr_scheduler_type": config.scheduler,
        "seed": config.seed,
        "output_dir": str(output_dir),
        "report_to": "none",
        "save_strategy": "steps",
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit,
        "save_safetensors": True,
        "logging_dir": str(logging_dir),
        "logging_first_step": True,
        "dataloader_num_workers": 0,
        "remove_unused_columns": True,
    }
    params = inspect.signature(SFTConfig).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"
    if "eval_steps" in params:
        kwargs["eval_steps"] = config.eval_steps
    if "max_seq_length" in params:
        kwargs["max_seq_length"] = sequence_length
    elif "max_length" in params:
        kwargs["max_length"] = sequence_length
    return SFTConfig(**kwargs)
