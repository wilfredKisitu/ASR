#!/usr/bin/env python3
"""Generate speech with a saved fine-tuned Spark-TTS model."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spark_tts.core.model_loader import (
    add_spark_source_to_path,
    download_model_snapshot,
    load_finetuned_llm,
)
from spark_tts.core.tokenizer_loader import load_bicodec
from spark_tts.inference.audio_export import save_audio
from spark_tts.inference.generator import generate_speech_from_text
from spark_tts.training.training_config import ProjectPaths, load_config
from spark_tts.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    parser.add_argument("--model-dir", help="Defaults to paths.finetuned_model in the config.")
    parser.add_argument("--text", required=True, help="Text to synthesize.")
    parser.add_argument("--output", help="Defaults to outputs/generated_audio/generated.wav.")
    parser.add_argument("--max-new-audio-tokens", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = ProjectPaths(config.paths)
    setup_logging(paths.logs / "inference.log")
    add_spark_source_to_path(paths.spark_source)

    download_model_snapshot(config.model.repository, paths.model_cache)
    audio_tokenizer, _ = load_bicodec(paths.model_cache)
    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else paths.finetuned_model
    model, tokenizer = load_finetuned_llm(model_dir, config.model.sequence_length)
    from unsloth import FastModel

    FastModel.for_inference(model)
    waveform = generate_speech_from_text(
        args.text,
        model,
        tokenizer,
        audio_tokenizer,
        temperature=config.inference.temperature,
        top_k=config.inference.top_k,
        top_p=config.inference.top_p,
        max_new_audio_tokens=(
            args.max_new_audio_tokens or config.inference.max_new_audio_tokens
        ),
    )
    if waveform.size == 0:
        raise RuntimeError("No semantic audio tokens were generated; no output was saved.")
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else paths.generated_audio / "generated.wav"
    )
    save_audio(
        waveform,
        int(audio_tokenizer.config.get("sample_rate", 16000)),
        output_path,
    )


if __name__ == "__main__":
    main()
