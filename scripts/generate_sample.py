#!/usr/bin/env python3
"""Generate the configured example utterance."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.yaml"))
    parser.add_argument("--text")
    parser.add_argument("--output", help="Defaults to outputs/generated_audio/sample.wav.")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths(config.paths)
    add_spark_source_to_path(paths.spark_source)
    download_model_snapshot(config.model.repository, paths.model_cache)
    audio_tokenizer, _ = load_bicodec(paths.model_cache)
    model, tokenizer = load_finetuned_llm(paths.finetuned_model, config.model.sequence_length)
    from unsloth import FastModel

    FastModel.for_inference(model)
    waveform = generate_speech_from_text(
        args.text or config.inference.sample_text,
        model,
        tokenizer,
        audio_tokenizer,
        temperature=config.inference.temperature,
        top_k=config.inference.top_k,
        top_p=config.inference.top_p,
        max_new_audio_tokens=config.inference.max_new_audio_tokens,
    )
    if waveform.size == 0:
        raise RuntimeError("No semantic audio tokens were generated; no output was saved.")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else paths.generated_audio / "sample.wav"
    )
    save_audio(waveform, int(audio_tokenizer.config.get("sample_rate", 16000)), output)


if __name__ == "__main__":
    main()
