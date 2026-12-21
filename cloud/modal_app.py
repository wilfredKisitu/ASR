#!/usr/bin/env python3
"""Run Spark-TTS training, evaluation, or inference on Modal GPUs."""

from __future__ import annotations

import os
import re
from dataclasses import replace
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
    "fast": "H200",
}

MODEL_MATRIX_PATH = PROJECT_ROOT / "configs/model_matrix.yaml"

volume = modal.Volume.from_name(
    "spark-tts-finetuning",
    create_if_missing=True,
    version=2,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .add_local_file(
        str(PROJECT_ROOT / "cloud/torch-constraints.txt"),
        remote_path="/tmp/torch-constraints.txt",
        copy=True,
    )
    .pip_install_from_requirements(
        str(PROJECT_ROOT / "requirements.txt"),
        extra_options="--constraint /tmp/torch-constraints.txt",
        index_url="https://pypi.org/simple",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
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
    model_repo: str | None = None,
) -> str:
    os.environ["OUTPUT_ROOT"] = str(REMOTE_DATA)
    os.environ["HF_HOME"] = str(REMOTE_DATA / ".cache" / "huggingface")
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    sys.path.insert(0, str(REMOTE_ROOT / "src"))

    from spark_tts.core.model_loader import (
        add_spark_source_to_path,
        download_model_snapshot,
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
    model_cache_dir: Path
    base_model_dir: Path
    if model_repo:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_repo).strip("-")
        model_cache_dir = REMOTE_DATA / "models" / slug
        base_model_dir = REMOTE_DATA / "models" / "Spark-TTS-0.5B"
        app_config.paths = replace(
            app_config.paths,
            output_root=str(REMOTE_DATA),
            model_cache=f"models/{slug}",
            checkpoints=f"checkpoints/{slug}",
            outputs=f"outputs/{slug}",
            logs=f"logs/{slug}",
            finetuned_model=f"checkpoints/{slug}/model",
        )
        app_config.model.repository = model_repo
    else:
        model_cache_dir = REMOTE_DATA / "models" / "Spark-TTS-0.5B"
        base_model_dir = model_cache_dir

    paths = ProjectPaths(app_config.paths)
    paths.create_directories()
    setup_logging(paths.logs / f"{task}.log")

    prepare_spark_source(paths.spark_source, app_config.model.source_repository)
    add_spark_source_to_path(paths.spark_source)
    if model_repo:
        download_model_snapshot(
            "unsloth/Spark-TTS-0.5B",
            base_model_dir,
        )
        download_model_snapshot(model_repo, model_cache_dir)
    else:
        download_model_snapshot(app_config.model.repository, model_cache_dir)
    audio_tokenizer, normalize = load_bicodec(base_model_dir)
    if task == "train":
        set_seed(app_config.training.seed)
        is_70b = model_repo is not None and "70B" in model_repo.upper()
        model, tokenizer = load_llm(
            model_repo or app_config.model.repository,
            model_cache_dir,
            app_config.model.sequence_length,
            download_snapshot=False,
            full_finetuning=not is_70b,
            load_in_4bit=is_70b,
            use_lora=is_70b,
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
            source_split=app_config.dataset.train_split,
            validation_fraction=app_config.dataset.validation_fraction,
            test_fraction=app_config.dataset.test_fraction,
            seed=app_config.training.seed,
            offload_tokenizer=False,
        )
        evaluation_dataset = prepare_dataset(
            audio_tokenizer,
            normalize,
            app_config.dataset.repository,
            app_config.dataset.name,
            app_config.dataset.evaluation_split,
            app_config.dataset.num_proc,
            source_split=app_config.dataset.train_split,
            validation_fraction=app_config.dataset.validation_fraction,
            test_fraction=app_config.dataset.test_fraction,
            seed=app_config.training.seed,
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
            evaluation_dataset=evaluation_dataset,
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
            source_split=app_config.dataset.train_split,
            validation_fraction=app_config.dataset.validation_fraction,
            test_fraction=app_config.dataset.test_fraction,
            seed=app_config.training.seed,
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
    model_repo: str | None = None,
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
            model_repo,
        )
    finally:
        volume.commit()


@app.function(
    image=image,
    volumes={str(REMOTE_DATA): volume},
    timeout=24 * 60 * 60,
)
def train(
    task: str,
    config: str,
    text: str,
    split: str,
    resume: str,
    skip_inference: bool,
    max_new_audio_tokens: int | None,
    model_repo: str | None = None,
) -> str:
    return _remote_runner(
        task,
        config,
        text,
        split,
        resume,
        skip_inference,
        max_new_audio_tokens,
        model_repo,
    )


@app.local_entrypoint()
def main(
    task: str = "train",
    preset: str = "training",
    config: str = "configs/default.yaml",
    matrix_config: str = "configs/model_matrix.yaml",
    model_repo: str = "",
    text: str = "",
    split: str = "",
    resume: str = "auto",
    skip_inference: bool = False,
    max_new_audio_tokens: int | None = None,
) -> None:
    """Run one operation on a Modal GPU selected from the named presets."""
    if task not in {"train", "evaluate", "inference", "matrix"}:
        raise ValueError("task must be one of: train, evaluate, inference, matrix")
    if preset not in GPU_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {', '.join(GPU_PRESETS)}")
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

    if task == "matrix":
        matrix_path = Path(matrix_config).expanduser()
        if not matrix_path.is_absolute():
            matrix_path = PROJECT_ROOT / matrix_path
        if not matrix_path.is_file():
            raise FileNotFoundError(f"Model matrix config does not exist: {matrix_path}")
        entries: list[dict[str, str]] = []
        current: dict[str, str] | None = None
        for line in matrix_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("- repository:"):
                if current:
                    entries.append(current)
                current = {"repository": stripped.split(":", 1)[1].strip()}
            elif current and stripped.startswith("preset:"):
                current["preset"] = stripped.split(":", 1)[1].strip()
        if current:
            entries.append(current)
        models = entries
        if not models:
            raise ValueError("Model matrix contains no models.")

        for item in models:
            repository = item["repository"]
            model_preset = item.get("preset", "training")
            if model_preset not in GPU_PRESETS:
                raise ValueError(
                    f"Unknown preset {model_preset!r} for {repository}; "
                    f"choose from {', '.join(GPU_PRESETS)}"
                )
            runner = train.with_options(gpu=GPU_PRESETS[model_preset])
            print(f"Training {repository} with preset {model_preset}")
            training_result = runner.remote(
                task="train",
                config=config_arg,
                text=text,
                split=split,
                resume=resume,
                skip_inference=True,
                max_new_audio_tokens=max_new_audio_tokens,
                model_repo=repository,
            )
            print(training_result)
            print(f"Evaluating {repository}")
            evaluation_result = runner.remote(
                task="evaluate",
                config=config_arg,
                text="",
                split=split,
                resume="none",
                skip_inference=True,
                max_new_audio_tokens=max_new_audio_tokens,
                model_repo=repository,
            )
            print(evaluation_result)
        return

    result = train.with_options(gpu=GPU_PRESETS[preset]).remote(
        task=task,
        config=config_arg,
        text=text,
        split=split,
        resume=resume,
        skip_inference=skip_inference,
        max_new_audio_tokens=max_new_audio_tokens,
        model_repo=model_repo or None,
    )
    print(result)
