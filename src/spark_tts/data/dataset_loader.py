"""Load and prepare Hugging Face datasets."""

import logging
from typing import Any

from datasets import Audio, load_dataset

from spark_tts.data.dataset_formatter import make_formatting_function
from spark_tts.utils.memory import clear_cuda_cache

logger = logging.getLogger(__name__)


def prepare_dataset(
    audio_tokenizer: Any,
    audio_volume_normalize: Any,
    repository: str,
    dataset_config: str | None,
    split: str,
    num_proc: int,
    source_split: str = "train",
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 3407,
    offload_tokenizer: bool = True,
) -> Any:
    logger.info(
        "Loading dataset %s (config: %s, source split: %s)...",
        repository,
        dataset_config,
        source_split,
    )
    dataset = load_dataset(repository, name=dataset_config, split=source_split)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16_000))
    if "speaker_id" in dataset.column_names and "source" not in dataset.column_names:
        dataset = dataset.rename_column("speaker_id", "source")

    missing = {"audio", "text"}.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    dataset = split_dataset(
        dataset,
        split=split,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    logger.info("Preparing %s partition (%d examples).", split, len(dataset))
    logger.info("Converting audio samples into BiCodec token sequences...")
    dataset = dataset.map(
        make_formatting_function(audio_tokenizer, audio_volume_normalize),
        remove_columns=["audio"],
        num_proc=None if num_proc <= 1 else num_proc,
        desc="Extracting Spark-TTS audio tokens",
    )
    logger.info("Prepared %d examples.", len(dataset))

    if offload_tokenizer:
        logger.info("Moving BiCodec and Wav2Vec2 components to CPU.")
        audio_tokenizer.model.cpu()
        audio_tokenizer.feature_extractor.cpu()
        clear_cuda_cache()
    return dataset


def split_dataset(
    dataset: Any,
    split: str,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> Any:
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must both be positive.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1.")

    partitions = dataset.train_test_split(
        test_size=validation_fraction + test_fraction,
        seed=seed,
    )
    holdout = partitions["test"].train_test_split(
        test_size=test_fraction / (validation_fraction + test_fraction),
        seed=seed,
    )
    split_datasets = {
        "train": partitions["train"],
        "validation": holdout["train"],
        "test": holdout["test"],
    }
    try:
        return split_datasets[split]
    except KeyError as exc:
        raise ValueError(
            f"Unknown dataset partition {split!r}; choose train, validation, or test."
        ) from exc
