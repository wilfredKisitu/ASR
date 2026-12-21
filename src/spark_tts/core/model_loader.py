"""Load the language model and Spark-TTS source checkout."""

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from unsloth import FastModel

logger = logging.getLogger(__name__)


def prepare_spark_source(source_dir: Path, repository_url: str) -> None:
    if source_dir.exists() and (source_dir / "sparktts").exists():
        logger.info("Using Spark-TTS source at %s", source_dir)
        return
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Cloning Spark-TTS source repository...")
    subprocess.run(
        ["git", "clone", "--depth", "1", repository_url, str(source_dir)],
        check=True,
    )


def download_model_snapshot(model_repo: str, model_dir: Path) -> None:
    logger.info("Downloading model snapshot from %s...", model_repo)
    snapshot_download(repo_id=model_repo, local_dir=str(model_dir))


def load_llm(
    model_repo: str,
    model_dir: Path,
    max_seq_length: int,
    download_snapshot: bool = True,
    full_finetuning: bool = True,
    load_in_4bit: bool = False,
    use_lora: bool = False,
) -> tuple[Any, Any]:
    if download_snapshot:
        download_model_snapshot(model_repo, model_dir)
    logger.info("Loading Spark-TTS LLM...")
    llm_dir = model_dir / "LLM"
    model_name = llm_dir if llm_dir.is_dir() else model_dir
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(model_name),
        max_seq_length=max_seq_length,
        dtype=dtype,
        full_finetuning=full_finetuning,
        load_in_4bit=load_in_4bit,
    )
    if use_lora:
        model = FastModel.get_peft_model(
            model,
            r=16,
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            random_state=3407,
            use_gradient_checkpointing="unsloth",
        )
    return model, tokenizer


def load_finetuned_llm(model_dir: Path, max_seq_length: int) -> tuple[Any, Any]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Fine-tuned model directory does not exist: {model_dir}")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return FastModel.from_pretrained(
        model_name=str(model_dir),
        max_seq_length=max_seq_length,
        dtype=dtype,
        full_finetuning=True,
        load_in_4bit=False,
    )


def add_spark_source_to_path(source_dir: Path) -> None:
    source = str(source_dir.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
