"""Typed application configuration and YAML loading."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


@dataclass
class ModelConfig:
    repository: str = "unsloth/Spark-TTS-0.5B"
    sequence_length: int = 1024
    source_repository: str = "https://github.com/SparkAudio/Spark-TTS"


@dataclass
class DatasetConfig:
    repository: str = "Bateesa/buaiir_voice_jap"
    name: str | None = None
    train_split: str = "train"
    evaluation_split: str = "validation"
    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    num_proc: int = 1


@dataclass
class TrainingConfig:
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_steps: int = 5
    max_steps: int = 60
    eval_steps: int = 10
    learning_rate: float = 2e-4
    fp16: bool = False
    bf16: bool = False
    logging_steps: int = 1
    save_steps: int = 1
    optimizer: str = "adamw_8bit"
    weight_decay: float = 0.001
    scheduler: str = "linear"
    seed: int = 3407
    save_total_limit: int | None = None


@dataclass
class InferenceConfig:
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 1.0
    max_new_audio_tokens: int = 2048
    sample_text: str = (
        "Hey there my name is Elise, <giggles> and I'm a speech generation model "
        "that can sound like a person."
    )


@dataclass
class PathsConfig:
    output_root: str = "."
    model_cache: str = "models/Spark-TTS-0.5B"
    spark_source: str = "external/Spark-TTS"
    checkpoints: str = "checkpoints"
    outputs: str = "outputs"
    logs: str = "logs"
    finetuned_model: str = "checkpoints/latest/model"


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    raw: dict[str, Any] = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)  # type: ignore[assignment]
    defaults = raw.pop("defaults", [])
    for section in defaults:
        section_path = config_path.parent / f"{section}.yaml"
        if not section_path.is_file():
            raise FileNotFoundError(f"Configuration section not found: {section_path}")
        raw[section] = OmegaConf.to_container(
            OmegaConf.load(section_path),
            resolve=True,
        )
    env_values = {
        "model": {
            "repository": os.getenv("SPARK_MODEL_REPO"),
            "sequence_length": os.getenv("MAX_SEQ_LENGTH"),
        },
        "dataset": {
            "repository": os.getenv("SPARK_DATASET_REPO"),
            "name": os.getenv("SPARK_DATASET_CONFIG"),
            "num_proc": os.getenv("DATASET_NUM_PROC"),
        },
        "training": {
            "batch_size": os.getenv("TRAIN_BATCH_SIZE"),
            "gradient_accumulation_steps": os.getenv("GRAD_ACCUM"),
            "warmup_steps": os.getenv("WARMUP_STEPS"),
            "max_steps": os.getenv("MAX_STEPS"),
            "learning_rate": os.getenv("LEARNING_RATE"),
            "save_steps": os.getenv("SAVE_STEPS"),
            "logging_steps": os.getenv("LOGGING_STEPS"),
            "seed": os.getenv("SEED"),
        },
        "paths": {"output_root": os.getenv("OUTPUT_ROOT")},
    }
    for section, values in env_values.items():
        for key, value in values.items():
            if value is not None:
                if key in {
                    "sequence_length",
                    "num_proc",
                    "batch_size",
                    "gradient_accumulation_steps",
                    "warmup_steps",
                    "max_steps",
                    "save_steps",
                    "logging_steps",
                    "seed",
                }:
                    value = int(value)
                elif key == "learning_rate":
                    value = float(value)
                raw.setdefault(section, {})[key] = value
    return AppConfig(
        model=ModelConfig(**raw.get("model", {})),
        dataset=DatasetConfig(**raw.get("dataset", {})),
        training=TrainingConfig(**raw.get("training", {})),
        inference=InferenceConfig(**raw.get("inference", {})),
        paths=PathsConfig(**raw.get("paths", {})),
    )


class ProjectPaths:
    """Resolve all configured paths relative to a single output root."""

    def __init__(self, config: PathsConfig):
        self.root = Path(config.output_root).expanduser().resolve()
        self.model_cache = self.resolve(config.model_cache)
        self.spark_source = self.resolve(config.spark_source)
        self.checkpoints = self.resolve(config.checkpoints)
        self.latest_checkpoints = self.checkpoints / "latest"
        self.best_checkpoints = self.checkpoints / "best"
        self.archive_checkpoints = self.checkpoints / "archive"
        self.outputs = self.resolve(config.outputs)
        self.generated_audio = self.outputs / "generated_audio"
        self.training_metrics = self.outputs / "training_metrics"
        self.evaluation = self.outputs / "evaluation"
        self.logs = self.resolve(config.logs)
        self.finetuned_model = self.resolve(config.finetuned_model)

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()

    def create_directories(self) -> None:
        for path in (
            self.model_cache.parent,
            self.spark_source.parent,
            self.latest_checkpoints,
            self.best_checkpoints,
            self.archive_checkpoints,
            self.generated_audio,
            self.training_metrics,
            self.evaluation,
            self.logs,
            self.finetuned_model.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
