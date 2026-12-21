# Spark-TTS fine-tuning

This project fine-tunes `unsloth/Spark-TTS-0.5B` on the
`Bateesa/buaiir_voice_jap` Japadhola speech dataset, converting examples to
Spark-TTS BiCodec tokens before TRL supervised fine-tuning. Audio is decoded at
16 kHz. Since the dataset publishes only a `train` split, the pipeline
reproducibly partitions it into 80% train, 10% validation, and 10% test. Training
uses validation for periodic evaluation; test evaluation is run separately.
Training is configured for full fine-tuning rather than LoRA.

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

The split seed follows `training.seed`; adjust `validation_fraction` and
`test_fraction` in `configs/dataset.yaml` to change the partition sizes.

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

Evaluate held-out SFT loss on validation (or explicitly on test):

```bash
python evaluate.py --split validation
python evaluate.py --split test
```

Other utilities:

```bash
python scripts/download_model.py
python scripts/prepare_dataset.py --split train
python scripts/generate_sample.py
```

## Run in the cloud with Modal

Use the Modal app when you want training, evaluation, or inference to run on a
remote GPU. From the repository root, install the Modal CLI and authenticate:

```bash
python -m pip install -r cloud/requirements-modal.txt
modal setup
```

Modal requires an account and payment method for GPU functions. The first run
creates a persistent Volume named `spark-tts-finetuning`; model downloads,
checkpoints, Hugging Face caches, logs, metrics, and generated audio are stored
there.

Choose a GPU preset for the workload:

| Preset | Modal GPU | Recommended use |
| --- | --- | --- |
| `economy` | T4 | Inference or small smoke tests |
| `balanced` | L40S | Inference and evaluation |
| `training` | A100-80GB | Default full fine-tuning configuration |
| `fast` | H200 | 141 GB GPU for the largest matrix models |

These are GPU selections, not guarantees against out-of-memory errors.
Availability and pricing depend on your Modal account and region.

Run training, resume training, evaluate, or generate speech:

```bash
# Train and generate the configured sample
modal run cloud/modal_app.py --task train --preset training

# Resume from the latest saved checkpoint
modal run cloud/modal_app.py --task train --preset training --resume auto

# Evaluate the configured validation split
modal run cloud/modal_app.py --task evaluate --preset balanced --split validation

# Generate audio from the fine-tuned model
modal run cloud/modal_app.py --task inference --preset economy --text "Hello from Spark-TTS."

# Running full evaluation
modal run cloud/modal_app.py --task evaluate --preset balanced --split validation

# evaluation 
modal volume get spark-tts-finetuning outputs/evaluation/metrics.yaml ./evaluation-metrics.yaml 

modal run cloud/modal_app.py \
  --task matrix \
  --config configs/default.yaml \
  --matrix-config configs/model_matrix.yaml \
  --split validation
```

### Save every checkpoint

The default cloud configuration now saves a Trainer checkpoint after every
training step and keeps them without a retention limit:

```yaml
save_steps: 1
save_total_limit: null
```

With the default `max_steps: 60`, this can create up to 60 checkpoint
directories in the `spark-tts-finetuning` Volume. Each checkpoint is stored
under `checkpoints/latest/checkpoint-N/`, while the completed full fine-tuned
model and tokenizer are exported separately to `checkpoints/latest/model/`.
Do not use this setting on a low-storage Volume if disk usage is a concern.

### Train and evaluate the full model matrix

Run every model listed in `configs/model_matrix.yaml` sequentially. Each model
is trained with a separate checkpoint/export, then evaluated on the configured
validation split:

```bash
modal run cloud/modal_app.py \
  --task matrix \
  --config configs/default.yaml \
  --matrix-config configs/model_matrix.yaml \
  --split validation
```

The matrix creates model-specific data under the persistent Volume:

```text
models/<model-slug>/                 downloaded model snapshot
checkpoints/<model-slug>/latest/     checkpoints and final model
outputs/<model-slug>/training_metrics/
outputs/<model-slug>/evaluation/     evaluation metrics
logs/<model-slug>/                   training and evaluation logs
```

The matrix uses the preset assigned to each model in `model_matrix.yaml`.
The 70B model uses 4-bit loading and LoRA to reduce memory pressure. It uses
the `fast` preset, currently an H200 with 141 GB GPU memory. Other matrix
entries use BF16 where CUDA is available, batch size 1, gradient accumulation
8, and a 1024-token sequence limit. GPU availability and cost depend on your
Modal account and region.

Use `--skip-inference` to omit training's sample generation, `--resume none` to
start a new run without deleting old checkpoints, or `--config` to select a
different YAML configuration under `configs/`. See [`cloud/README.md`](cloud/README.md)
for details on storage, presets, and additional options.

## Evaluation results

The downloaded evaluation report is [`evaluation-metrics.yaml`](evaluation-metrics.yaml).
The report contains the following validation metrics:

| Metric | Value |
| --- | ---: |
| Evaluation loss | 5.762566089630127 |
| Model preparation time | 0.0048 seconds |
| Evaluation runtime | 4.3517 seconds |
| Evaluation throughput | 44.121 samples/second |
| Evaluation throughput | 11.03 steps/second |

The evaluation recorded an average loss of **5.762566** over the validation
run, with **44.121 samples evaluated per second**. These values describe one
downloaded evaluation report and do not establish a comparison against a
baseline or another checkpoint.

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
