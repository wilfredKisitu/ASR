"""Load and prepare Hugging Face datasets."""

import logging
from typing import Any

from datasets import load_dataset

from spark_tts.data.dataset_formatter import make_formatting_function
from spark_tts.utils.memory import clear_cuda_cache

logger = logging.getLogger(__name__)


def prepare_dataset(
    audio_tokenizer: Any,
    audio_volume_normalize: Any,
    repository: str,
    dataset_config: str,
    split: str,
    num_proc: int,
) -> Any:
    logger.info("Loading dataset %s / %s (%s)...", repository, dataset_config, split)
    dataset = load_dataset(repository, dataset_config, split=split)
    if "speaker_id" in dataset.column_names and "source" not in dataset.column_names:
        dataset = dataset.rename_column("speaker_id", "source")

    missing = {"audio", "text"}.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    logger.info("Converting audio samples into BiCodec token sequences...")
    dataset = dataset.map(
        make_formatting_function(audio_tokenizer, audio_volume_normalize),
        remove_columns=["audio"],
        num_proc=None if num_proc <= 1 else num_proc,
        desc="Extracting Spark-TTS audio tokens",
    )
    logger.info("Prepared %d examples.", len(dataset))

    logger.info("Moving BiCodec and Wav2Vec2 components to CPU.")
    audio_tokenizer.model.cpu()
    audio_tokenizer.feature_extractor.cpu()
    clear_cuda_cache()
    return dataset
