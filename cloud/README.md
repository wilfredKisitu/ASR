# Run Spark-TTS on Modal

`modal_app.py` runs the existing `spark_tts` package modules in a Modal
container. It does not duplicate model, dataset, training, evaluation, or
inference logic. The app builds an image from the repository's existing
`requirements.txt` and `src/`, and pins the CUDA 12.8 stack to PyTorch
2.11.0, Torchvision 0.26.0, torchaudio 2.11.0, and torchcodec 0.11.1. These
matching versions are constrained during dependency resolution to prevent
Unsloth or another dependency from selecting incompatible Torch/CUDA packages.
The requirements also install `soxr` (needed by Spark-TTS), `librosa` and
`soundfile` (Hugging Face audio decoding), and PyAV (an audio decoder fallback).
The app attaches a persistent Modal Volume and selects the GPU preset locally
with `train.with_options(gpu=...)`.

## Install and authenticate

From the repository root, install the Modal CLI and authenticate:

```bash
python -m pip install -r cloud/requirements-modal.txt
modal setup
```

Modal requires a configured account and payment method for GPU functions. The
first run creates a Modal Volume named `spark-tts-finetuning`; checkpoints,
model downloads, Hugging Face caches, logs, metrics, and generated audio persist
there across runs. You can inspect and download files with `modal volume ls`
and `modal volume get`.

## GPU presets

All presets can run each task; the recommended fit differs:

| Preset | Modal GPU | Typical use |
| --- | --- | --- |
| `economy` | T4 | Inference or small smoke tests; least GPU memory |
| `balanced` | L40S | Inference and evaluation with more memory/performance |
| `training` | A100-80GB | Recommended starting point for the default full fine-tune |
| `fast` | H200 | 141 GB GPU for the largest matrix models |

These are hardware selections, not guarantees against out-of-memory errors.
The default is full fine-tuning, so use `training` for the supplied settings.
Smaller GPUs may need a lower batch size, sequence length, or a different
fine-tuning method. GPU availability and pricing depend on Modal and your
account.

## Run

Run training and create the configured sample audio:

```bash
modal run cloud/modal_app.py --task train --preset training
```

Resume from the newest `checkpoints/latest/checkpoint-N` saved in the volume:

```bash
modal run cloud/modal_app.py --task train --preset training --resume auto
```

Start a fresh run without deleting old checkpoints:

```bash
modal run cloud/modal_app.py --task train --preset training --resume none --skip-inference
```

Evaluate the configured validation split:

```bash
modal run cloud/modal_app.py --task evaluate --preset balanced --split validation
```

Evaluate the held-out test split after training:

```bash
modal run cloud/modal_app.py --task evaluate --preset balanced --split test
```

Generate speech from the exported model:

```bash
modal run cloud/modal_app.py --task inference --preset economy --text "Hello from Spark-TTS."
```

Train and evaluate every model in `configs/model_matrix.yaml`, keeping a
separate snapshot, checkpoint set, export, and metrics report for each:

```bash
modal run cloud/modal_app.py \
  --task matrix \
  --config configs/default.yaml \
  --matrix-config configs/model_matrix.yaml \
  --split validation
```

Choose another project configuration by placing the YAML file inside
`configs/`, then pass its path relative to the repository root:

```bash
modal run cloud/modal_app.py --task train --preset training --config configs/default.yaml
```

Pass `--max-new-audio-tokens 512` to bound generation length. The runtime
configuration is read with the same `load_config` helper as the local entry
points. `OUTPUT_ROOT` is set to the attached Volume in the Modal container so
configured outputs are persisted rather than written into the temporary
container filesystem.

## Notes

- The first Modal invocation builds the image and downloads model and dataset
  files; expect startup time and storage use.
- Spark-TTS source is cloned into the persistent Volume by the existing model
  loader utility.
- The Modal worker disables Unsloth compilation and fast generation to avoid
  the CUDA `index_copy_` device-side assertion seen during generated samples.
  Generation may be slower as a result.
- Do not run two training jobs against this same Volume simultaneously.
- Review Modal GPU pricing and delete the Volume when its data is no longer
  needed.
