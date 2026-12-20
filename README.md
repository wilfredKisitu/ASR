# Spark-TTS fine-tuning

This project fine-tunes `unsloth/Spark-TTS-0.5B` on the `google/WaxalNLP`
`swa_tts` dataset, converting examples to Spark-TTS BiCodec tokens before TRL
supervised fine-tuning. Training is configured for full fine-tuning rather than
LoRA.

## Setup

Use Linux with a compatible NVIDIA CUDA/PyTorch stack. Unsloth and
bitsandbytes are GPU-oriented; CPU training is not a practical target for this
configuration.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install matching PyTorch and torchaudio builds for your CUDA runtime first.
pip install -r requirements.txt
```

If dependency resolution reports a PyTorch/CUDA conflict, install a compatible
PyTorch + torchaudio pair first and follow Unsloth's current installation
instructions.

## Configuration

`configs/default.yaml` is the configuration loaded by all entry points. The
other YAML files provide the model, dataset, training, and inference sections.
`config.json` contains the complete default settings in JSON form. You can pass
another full YAML or JSON file with `--config`.

The original environment variables remain supported. Start from `.env.example`
and export any values you want to override, for example:

```bash
export OUTPUT_ROOT=/path/to/persistent/storage
export MAX_STEPS=100
python train.py --skip-inference
```

`OUTPUT_ROOT` is the root for model cache, checkpoints, outputs, and logs.

## Entrypoints

Train and generate a sample after training:

```bash
python train.py
```

Useful training options:

```bash
python train.py --resume none --skip-inference
python train.py --resume checkpoints/latest/checkpoint-20
python train.py --inference-text "Hello from Spark-TTS."
```

Standalone generation from the exported model:

```bash
python inference.py --text "Hello from Spark-TTS."
```

Evaluate held-out SFT loss (the configured dataset must provide the selected
evaluation split):

```bash
python evaluate.py --split validation
```

Other utilities:

```bash
python scripts/download_model.py
python scripts/prepare_dataset.py --split train
python scripts/generate_sample.py
```

Run focused tests with:

```bash
PYTHONPATH=src pytest
```

## Project layout

- `train.py`, `inference.py`, `evaluate.py`: command-line entry points.
- `src/spark_tts/core`: model, BiCodec tokenizer, and device loading.
- `src/spark_tts/data`: audio preprocessing, feature extraction, tokenization,
  and Hugging Face dataset preparation.
- `src/spark_tts/training`: TRL trainer setup, callbacks, and checkpoint logic.
- `src/spark_tts/inference`: token parsing, speech generation, and WAV export.
- `src/spark_tts/evaluation`: held-out loss evaluation and metrics output.
- `configs/`: default YAML configuration and section-level reference files.
- `scripts/`: model download, dataset preparation, and sample generation.

## Generated files

- `checkpoints/latest/checkpoint-N/`: periodic Trainer checkpoints (up to three).
- `checkpoints/latest/model/`: final exported model and tokenizer.
- `checkpoints/best/` and `checkpoints/archive/`: reserved for promoted and
  archived checkpoints; the current Trainer run does not select or archive
  checkpoints automatically.
- `outputs/generated_audio/`: synthesized WAV files.
- `outputs/training_metrics/`: JSONL progress logs and final training metrics.
- `outputs/evaluation/`: evaluation metrics.
- `logs/`: human-readable entry point logs.
- `models/Spark-TTS-0.5B/`: downloaded model snapshot.
- `external/Spark-TTS/`: Spark-TTS source checkout.

The first dataset-tokenization run can be slow and use substantial memory.
Hugging Face Datasets caches mapping results when fingerprints match. Point
`OUTPUT_ROOT` to persistent storage if checkpoints must survive a temporary
runtime reset.

Check model and dataset licenses and usage terms before redistribution or
commercial use.
