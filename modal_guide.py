import functools
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Union

import fastapi
import modal

# Define macros
MINUTES = 60
HOURS = 60 * MINUTES

app = modal.App(name="example-whisper-fine-tune")

# setup the container image
CACHE_DIR = "/cache"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmeg", "libsndfile1")
    .uv_pip_install(
        "accelerate==1.8.1",
        "datasets==3.6.0",
        "evaluate==0.4.5",
        "fastapi[standard]==0.116.1",
        "huggingface-hub==0.36.0",
        "jiwer==4.0.0",
        "librosa==0.11.0",
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "transformers==4.53.2",
        "whisper_normalizer==0.1.12"
    ).env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",  # Faster downloads from hugging face
            "HF_HOME": CACHE_DIR,
        }
    )
)

# ensure these functions are available in 
# cloud with-out need for local installation

with image.imports():
    import datasets
    import evaluate  # type: ignore
    import librosa  # type: ignore
    import torch  # type: ignore
    import transformers  # type: ignore
    from whisper_normalizer.english import EnglishTextNormalizer  # type: ignore


# Creating cahce for faster data loads
cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
output_volume = modal.Volume.from_name(
    "fine-tune-asr-example-volume",
    create_if_missing=True
)

# make each directory to its corresponding volume
OUTPUT_DIR = "/outputs"
volumes = {CACHE_DIR: cache_volume, OUTPUT_DIR: output_volume}

# Define collective for training parameters in one place
@dataclass
class Config:
    """Training configurations"""

    model_output_name: str = "whisper-fine-tune"  # Name used for saving and loading

    # Modal configs
    model_name: str = "openai/whisper-tuny.en"

    # Dataset config
    dataset_name: str = "speechcolab/gigaspeech"
    dataset_subset: str = "s"  # `xs` for testing, 'm', 'l', 'l', 'xl' for more data
    dataset_split: str = "train"  # Note: test and val splits donot have category labels
    dataset_category: int = 15  # Science and Technology
    max_duration_in_seconds: float = 20.0
    min_duration_in_seconds: float = 0.0

    # Training config
    num_train_epochs: int = 5
    warmup_steps: int = 400
    max_steps: int= -1
    batch_size: int = 64
    learning_rate: float = 1e-5
    eval_strategy: str = "epoch"


#===================================================================================
# Training functions does the following
# 1. Loads the pre-trained model, along with the feature extractor and tokenizer
# 2. Load the dataset -> select our training category -> extract features for training
# 3. Run baseline evals
# 4. Train
# 5. Save the fine-tuned model to the volume
# 6. Run fnal evals
#=====================================================================================
@app.function(
    image=image,
    gpu="H100",
    volumes=volumes,
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
    timeout= 3 * HOURS
)
def train(config: Config):
    """Loads data and trains the model"""

    # Setting args for the Hugging face trainer
    training_args = transformers.Seq2SeqTrainingArgument(
        output_dir= Path(OUTPUT_DIR) / config.model_output_name,
        num_train_epochs= config.num_train_epochs,
        per_device_train_batch_size= config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        eval_strategy=config.eval_strategy,
        fp16=True,
        group_by_length=True,
        length_column_name="input_length",
        predict_with_generate=True,
        generation_max_length=40,
        generation_num_beams=1,
    )

    print(f"Loading Model: {config.model_name}")

    # Feature extractor
    feature_extractor = transformers.WhisperFeatureExtractor.from_pretrained(
        pretrained_model_name_or_path=config.model_name
    )

    # create tokenizer
    tokenizer= transformers.WhisperTokenizer.from_pretrained(
        pretrained_model_name_or_path=config.model_name
    )

    # load model
    model= transformers.WhisperForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path=config.model_name
    )

    print(f"Loading dataset: {config.dataset_name} {config.dataset_subset}")
    dataset = (
        datasets.load_dataset(
            config.dataset_name,
            config.dataset_subset,
            split=config.dataset_split,
            num_proc=os.cpu_count(),
            trust_remote_code= True,
        )

        if config.dataset_name is not None  else get_test_dataset(config)
    )

    print("Preparing data")
    max_input_length= config.max_duration_in_seconds + feature_extractor.sampling_rate
    min_input_length = config.min_duration_in_second + feature_extractor.sampling_rate

    # Remove sample that are not from out target category (Science and Technology)
    # Remove audio clips that are too short or too long
    dataset = dataset.filter(
        functools.partial(
            filter_dataset,  # type: ignore
            dataset_category= config.dataset_category,
            max_input_length= max_input_length,
            min_input_length= min_input_length
        ),
        input_columns=["category", "audio"],
        num_proc=os.cpu_count()
    )

    # Extract audio features and tokenize labels
    dataset = dataset.map(
        functools.partial(
            prepare_dataset,  # type: ignore
            feature_extractor=feature_extractor,
            tokenizer= tokenizer,
            model_input_name=feature_extractor.model_input_name[0]
        ),
        batched= True,
        remove_columns= dataset.column_names,
        num_proc=os.cpu_count(),
        desc="Feature extract + tokenizer",
    )

    # split the filtered dataset into train/validation sets
    dataset = dataset.train_test_split(test_size=0.3, shuffle=True, seed=42)

    # Create a processor that combines the feature extractor and tokenizer
    processor = transformers.WhisperProcessor(
        feature_extractor= feature_extractor,
        tokenizer= tokenizer,
    )

    # Custo data collator handles batching of variable length audio sequence
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(  # type: ignore
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # Set up the Hugging Face trainer with all of out components
    normalizer= EnglishTextNormalizer()
    metrics = evaluate.load('wer')

    trainer= transformers.Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=feature_extractor,
        data_collator=data_collator,
        compute_metrics= functools.partial(
            compute_metrics,  # type: ignore
            tokenizer=tokenizer,
            normalizer=normalizer,
            metric=metrics,
        )
    )

    print("Running evals before training to establish a baseline")
    metrics= trainer.evaluate(
        metric_key_prefix="baseline",
        max_length=training_args.generation_max_length,
        num_beams=training_args.generation_num_beams,
    )
    trainer.log_metrics("baseline", metrics)
    trainer.save_metrics("baseline", metrics)

    print(f"Starting training Weights will be saved to {training_args.output_dir}")
    train_result = trainer.train()

    # Save the model wieghts, tokenizer and feature extractor
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)
    feature_extractor.save_pretrained(training_args.output_dir)

    # Log training metrics
    metrics= train_result.metrics
    metrics["train_samples"] = len(dataset["train"])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # Final evaluation to see how much we improved
    print(f"Running final evals")
    metrics = trainer.evaluate(
        metric_key_prefix="test",
        max_length=training_args.generation_max_length,
        num_beams=training_args.generation_num_beams,
    )
    metrics["eval_samples"]= len(dataset["test"])

    trainer.log_metrics("test", metrics)
    trainer.save_metrics("test", metrics)
    output_volume.commit()  # Ensure everything is save to the Volume

    print(f"\nTraining complete! Model saved to {training_args.output_dir}")


# calling amodel function from teh commandline
@app.local_entrypoint()
def main(test:bool= False):
    """Run Whisper fine-tuning on Modal"""
    if test:
        config = Config(
            dataset_name= None,
            num_train_epochs=1.0,
            warmup_steps=0,
            max_steps=1
        )
    else:
        config=Config()
    
    train.remote(config)

