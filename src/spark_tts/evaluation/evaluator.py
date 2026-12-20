"""Run a held-out SFT loss evaluation."""

import logging
from pathlib import Path
from typing import Any

from spark_tts.training.trainer import make_trainer
from spark_tts.training.training_config import TrainingConfig
from spark_tts.evaluation.metrics import save_metrics

logger = logging.getLogger(__name__)


def evaluate_model(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    training_config: TrainingConfig,
    sequence_length: int,
    output_dir: Path,
    logging_dir: Path,
    metrics_path: Path,
) -> dict[str, Any]:
    trainer = make_trainer(
        model,
        tokenizer,
        dataset,
        training_config,
        sequence_length,
        output_dir,
        logging_dir,
        metrics_path.with_suffix(".jsonl"),
        evaluation_dataset=dataset,
    )
    metrics = trainer.evaluate()
    save_metrics(metrics, metrics_path)
    logger.info("Evaluation metrics: %s", metrics)
    return metrics
