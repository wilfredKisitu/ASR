#!/usr/bin/env python3
"""Run Spark-TTS training, evaluation, or inference on Modal GPUs."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/workspace")
REMOTE_DATA = Path("/mnt/spark-tts-data")
REMOTE_CONFIGS = REMOTE_ROOT / "configs"

GPU_PRESETS = {
    "economy": "T4",
    "balanced": "L40S",
    "training": "A100-80GB",
    "fast": "H100",
}

volume = modal.Volume.from_name(
    "spark-tts-finetuning",
    create_if_missing=True,
    version=2,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install(
        "torch",
        "torchaudio",
        index_url="https://download.pytorch.org/whl/cu128",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install_from_requirements(str(PROJECT_ROOT / "requirements.txt"))
    .add_local_dir(str(PROJECT_ROOT / "src"), remote_path=str(REMOTE_ROOT / "src"))
    .add_local_dir(str(PROJECT_ROOT / "configs"), remote_path=str(REMOTE_CONFIGS))
)

app = modal.App("spark-tts-finetuning")


def _run_task(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
) -> str:
    os.environ["OUTPUT_ROOT"] = str(REMOTE_DATA)
    os.environ["HF_HOME"] = str(REMOTE_DATA / ".cache" / "huggingface")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    sys.path.insert(0, str(REMOTE_ROOT / "src"))

    from spark_tts.core.model_loader import (
        add_spark_source_to_path,
        load_finetuned_llm,
        load_llm,
        prepare_spark_source,
    )
    from spark_tts.core.tokenizer_loader import load_bicodec
    from spark_tts.data.dataset_loader import prepare_dataset
    from spark_tts.evaluation.evaluator import evaluate_model
    from spark_tts.inference.audio_export import save_audio
    from spark_tts.inference.generator import generate_speech_from_text
    from spark_tts.training.trainer import train_model
    from spark_tts.training.training_config import ProjectPaths, load_config
    from spark_tts.utils.logging import setup_logging
    from spark_tts.utils.reproducibility import set_seed

    config_path = Path(config).expanduser()
    if not config_path.is_absolute():
        config_path = REMOTE_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Modal config file does not exist: {config_path}")

    app_config = load_config(config_path)
    paths = ProjectPaths(app_config.paths)
    paths.create_directories()
    setup_logging(paths.logs / f"{task}.log")

    prepare_spark_source(paths.spark_source, app_config.model.source_repository)
    add_spark_source_to_path(paths.spark_source)
    audio_tokenizer, normalize = load_bicodec(paths.model_cache)
    if task == "train":
        set_seed(app_config.training.seed)
        model, tokenizer = load_llm(
            app_config.model.repository,
            paths.model_cache,
            app_config.model.sequence_length,
        )
    else:
        model, tokenizer = load_finetuned_llm(
            paths.finetuned_model,
            app_config.model.sequence_length,
        )

    if task == "train":
        dataset = prepare_dataset(
            audio_tokenizer,
            normalize,
            app_config.dataset.repository,
            app_config.dataset.name,
            app_config.dataset.train_split,
            app_config.dataset.num_proc,
        )
        trainer = train_model(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            config=app_config.training,
            sequence_length=app_config.model.sequence_length,
            output_dir=paths.latest_checkpoints,
            logging_dir=paths.logs,
            metrics_path=paths.training_metrics / "metrics.jsonl",
            final_model_dir=paths.finetuned_model,
            final_metrics_path=paths.training_metrics / "training_metrics.json",
            resume=resume,
        )
        if not skip_inference:
            from unsloth import FastModel

            FastModel.for_inference(trainer.model)
            waveform = generate_speech_from_text(
                text or app_config.inference.sample_text,
                trainer.model,
                tokenizer,
                audio_tokenizer,
                temperature=app_config.inference.temperature,
                top_k=app_config.inference.top_k,
                top_p=app_config.inference.top_p,
                max_new_audio_tokens=(
                    max_new_audio_tokens or app_config.inference.max_new_audio_tokens
                ),
            )
            if waveform.size:
                save_audio(
                    waveform,
                    int(audio_tokenizer.config.get("sample_rate", 16000)),
                    paths.generated_audio / "training_sample.wav",
                )
        return f"Training complete. Model exported to {paths.finetuned_model}"

    if task == "evaluate":
        dataset = prepare_dataset(
            audio_tokenizer,
            normalize,
            app_config.dataset.repository,
            app_config.dataset.name,
            split or app_config.dataset.evaluation_split,
            app_config.dataset.num_proc,
        )
        metrics_path = paths.evaluation / "metrics.yaml"
        metrics = evaluate_model(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            training_config=app_config.training,
            sequence_length=app_config.model.sequence_length,
            output_dir=paths.latest_checkpoints,
            logging_dir=paths.logs,
            metrics_path=metrics_path,
        )
        return f"Evaluation complete. Metrics: {metrics}"

    if task == "inference":
        if not text.strip():
            raise ValueError("Provide non-empty --text when task is inference.")
        from unsloth import FastModel

        FastModel.for_inference(model)
        waveform = generate_speech_from_text(
            text,
            model,
            tokenizer,
            audio_tokenizer,
            temperature=app_config.inference.temperature,
            top_k=app_config.inference.top_k,
            top_p=app_config.inference.top_p,
            max_new_audio_tokens=(
                max_new_audio_tokens or app_config.inference.max_new_audio_tokens
            ),
        )
        if waveform.size == 0:
            raise RuntimeError("No semantic audio tokens were generated.")
        output_path = paths.generated_audio / "generated.wav"
        save_audio(
            waveform,
            int(audio_tokenizer.config.get("sample_rate", 16000)),
            output_path,
        )
        return f"Inference complete. Audio saved to {output_path}"

    raise ValueError(f"Unsupported task {task!r}; choose train, evaluate, or inference.")


def _remote_runner(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
) -> str:
    try:
        return _run_task(
            task,
            config,
            text,
            split,
            resume,
            skip_inference,
            max_new_audio_tokens,
        )
    finally:
        volume.commit()


@app.function(
    name="run_economy",
    image=image,
    gpu=GPU_PRESETS["economy"],
    volumes={str(REMOTE_DATA): volume},
    timeout=24 * 60 * 60,
)
def run_economy(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
) -> str:
    return _remote_runner(task, config, text, split, resume, skip_inference, max_new_audio_tokens)


@app.function(
    name="run_balanced",
    image=image,
    gpu=GPU_PRESETS["balanced"],
    volumes={str(REMOTE_DATA): volume},
    timeout=24 * 60 * 60,
)
def run_balanced(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
) -> str:
    return _remote_runner(task, config, text, split, resume, skip_inference, max_new_audio_tokens)


@app.function(
    name="run_training",
    image=image,
    gpu=GPU_PRESETS["training"],
    volumes={str(REMOTE_DATA): volume},
    timeout=24 * 60 * 60,
)
def run_training(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
) -> str:
    return _remote_runner(task, config, text, split, resume, skip_inference, max_new_audio_tokens)


@app.function(
    name="run_fast",
    image=image,
    gpu=GPU_PRESETS["fast"],
    volumes={str(REMOTE_DATA): volume},
    timeout=24 * 60 * 60,
)
def run_fast(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
) -> str:
    return _remote_runner(task, config, text, split, resume, skip_inference, max_new_audio_tokens)


@app.local_entrypoint()
def main(
    task: str = "train",
    preset: str = "training",
    config: str = "configs/default.yaml",
    text: str = "",
    split: str = "",
    resume: str = "auto",
    skip_inference: bool = False,
    max_new_audio_tokens: int | None = None,
) -> None:
    """Run one operation, selecting a Modal GPU preset."""
    runners = {
        "economy": run_economy,
        "balanced": run_balanced,
        "training": run_training,
        "fast": run_fast,
    }
    if task not in {"train", "evaluate", "inference"}:
        raise ValueError("task must be one of: train, evaluate, inference")
    if preset not in runners:
        raise ValueError(f"Unknown preset {preset!r}; choose from {', '.join(runners)}")
    if task == "inference" and not text.strip():
        raise ValueError("Pass --text when task is inference.")

    config_path = Path(config).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    try:
        config_arg = config_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("Config must be inside the project directory.") from exc
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")

    result = runners[preset].remote(
        task=task,
        config=config_arg,
        text=text,
        split=split,
        resume=resume,
        skip_inference=skip_inference,
        max_new_audio_tokens=max_new_audio_tokens,
    )
    print(result)
