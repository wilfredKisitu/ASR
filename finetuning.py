import modal

# Hardware configrations
PRESET = {
    "t4": {
         "gpu": "T4", 
         "cpu": 4.0, 
         "memory": 16384, 
         "timeout": 1800
        },
    "a10g": {
         "gpu": 
         "A10G", 
         "cpu": 4.0, 
         "memory": 116384, 
         "timeout": 3600
        },

    "h100": {
        "gpu": "H100",
        "cpu": 8.0,
        "memory": 32768,
        "timeout": 3600,
    },
}

# Create the app function
app = modal.App("cs336-train")
vol = modal.Volume.from_name(
     "tts-data", 
     create_if_missing=True
)

# Initialize Image
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install(
        "torch",
        "torchaudio",
        "datasets",
        "transformers",
        "peft",
        "huggingface_hub",
        "bitsandbytes",
        "accelerate",
        "soundfile",
        "librosa",
        "scipy",
        "torchcodec",
        "liger-kernel",
    )
)

@app.function(
    image= image, 
    cpu=8.0,
    memory=16*1024, 
    volumes={"/data": vol}, 
    timeout=3600
)
def finetune_tts_model():
    import io
    import torch
    import torchaudio
    import os
    from dataclasses import dataclass
    from typing import Dict, Any, List
    from datasets import load_dataset, Audio
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        AutoProcessor,
        EncodecModel,
        BitsAndBytesConfig,
        TrainingArguments,
        Trainer
    )

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from dataclasses import dataclass
    from datasets import Dataset
    import warnings
    warnings.filterwarnings(action="ignore")


    # 1. BASE CONFIGURATIONS
    BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B"
    CODEC_MODEL_ID = "facebook/encodec_24khz"
    FINETUNE_MODE = "qlora"
    OUTPUT_DIR = f"/data/tts-{FINETUNE_MODE}-checkpoints"
    MAX_AUDIO_SECONDS = 20.0   # Cap sequence length for T4 VRAM safety

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IS_H100_OR_AMPERE= torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >=8
    COMPUTE_DTYPE = torch.bfloat16 if IS_H100_OR_AMPERE else torch.float16

    # print current device we are running one
    print(
        f"Running on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"} | Mode: {FINETUNE_MODE} | Dtype: {COMPUTE_DTYPE}"
    )

    # Load the tokenizer and audio codec and extend vocabulary
    tokenizer= AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load frozen Encodec 24kHZ (8 codebooks x 1024 entries = 8192 discrete audio tokens)
    codec_model = EncodecModel.from_pretrained(CODEC_MODEL_ID).to(DEVICE).eval()
    codec_processor = AutoProcessor.from_pretrained(CODEC_MODEL_ID)

    NUM_CODEBOOKS = 8
    CODEBOOK_SIZE = 1024
    SPECIAL_TOKENS = ["<|tts_start|>", "<|audio_start|>", "<|audio_end|>"]
    AUDIO_TOKENS = [
        f"<|aud_{cb}_{code}|>" \
        for cb in range(NUM_CODEBOOKS) for code in range(CODEBOOK_SIZE)
    ]

    ## add special tokens
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    tokenizer.add_tokens(AUDIO_TOKENS)


    repo_id = "MikhailT/lj-speech"

    # Discover the available Parquet shards
    api = HfApi()
    files = api.list_repo_files(repo_id, repo_type="dataset")

    parquet_files = sorted(
        f for f in files if f.endswith(".parquet")
    )

    # Load only the first shard, using streaming
    urls = [f"https://huggingface.co/datasets/{repo_id}/resolve/main/{parquet_files[0]}"]

    # Load raw dataset
    raw_dataset = load_dataset(
        "parquet",
        data_files=urls,
        split="train",
        streaming=True
    )

    # cast the audi columns
    raw_dataset = raw_dataset.cast_column(
        "audio",
        Audio(sampling_rate=24000)
    )

    # 1. Define missing token IDs and offsets
    # Find the index of our custom special tokens
    AUDIO_TOKEN_OFFSET = tokenizer.convert_tokens_to_ids("<|aud_0_0|>")
    AUDIO_END_ID = tokenizer.convert_tokens_to_ids("<|audio_end|>")



    @torch.no_grad()
    def encode_sample(example: Dict[str, Any]) -> Dict[str, List[int]]:
        audio_data = example["audio"]

        # Resolve lazy-loaded AudioDecoder or dictionary format
        if isinstance(audio_data, dict) and "array" in audio_data:
            array = audio_data["array"]
        elif isinstance(audio_data, dict) and "bytes" in audio_data:
            # Load waveform from raw bytes in-memory
            waveform, sr = torchaudio.load(io.BytesIO(audio_data["bytes"]))
            if sr != 24000:
                waveform = torchaudio.functional.resample(waveform, sr, 24000)
            array = waveform.squeeze(0).numpy()
        else:
            # Handle lazy-loaded object or dict by decoding it
            decoded = audio_data if isinstance(audio_data, dict) else dict(audio_data)
            if "bytes" in decoded:
                waveform, sr = torchaudio.load(io.BytesIO(decoded["bytes"]))
                if sr != 24000:
                    waveform = torchaudio.functional.resample(waveform, sr, 24000)
                array = waveform.squeeze(0).numpy()
            else:
                raise KeyError("Could not extract audio array or bytes from sample.")

        waveform = torch.tensor(
            array,
            dtype=torch.float32
        )

        max_samples = int(MAX_AUDIO_SECONDS * 24000)  # filtration
        waveform = waveform[:max_samples]

        inputs = codec_processor(
            raw_audio=waveform.numpy(),
            sampling_rate=24000,
            return_tensors="pt"
        )

        # Fixed KeyError: extract input_values and optional padding mask if present
        input_values = inputs["input_values"].to(DEVICE)
        padding_mask = inputs.get("padding_mask", None)
        if padding_mask is not None:
            padding_mask = padding_mask.to(DEVICE)

        encoder_outputs = codec_model.encode(
            input_values,
            padding_mask,
            bandwidth=6.0  # 6.0 kbps -> 8 codebooks
        )

        # audio_codes shapes: [1, 1, num_codebooks=8, num_frames] -> (8, num_frames)
        codes = encoder_outputs.audio_codes[0, 0].cpu()

        # Flatten interleaved codebooks per frame into global token IDs
        num_frames = codes.shape[1]
        flattened_audio_ids = []

        for t in range(num_frames):
            for cb in range(NUM_CODEBOOKS):
                token_id = AUDIO_TOKEN_OFFSET + (cb * CODEBOOK_SIZE) + int(codes[cb, t])
                flattened_audio_ids.append(token_id)

        text_prompt = f"<|tts_start|>{example['normalized_text']}<|audio_start|>"
        text_ids = tokenizer(text_prompt, add_special_tokens=False)["input_ids"]

        input_ids = text_ids + flattened_audio_ids + [AUDIO_END_ID]

        # Mask text prompt loss (-100) so the model learns strictly to predict audio tokens
        labels = ([-100] * len(text_ids)) + flattened_audio_ids + [AUDIO_END_ID]

        return {
            "input_ids": input_ids,
            "labels": labels
        }

    # 2. Fix the AttributeError by converting the stream to an in-memory dataset
    # Since we only want a subset (e.g., first 500 samples), we take them and construct a normal Dataset

    print("Streaming and tokenizing samples...")
    streamed_samples = list(raw_dataset.take(500))

    # Map over the in-memory items using standard Dataset operations
    normal_dataset = Dataset.from_list(streamed_samples)
    tokenized_dataset = normal_dataset.map(
        encode_sample,
        remove_columns=normal_dataset.column_names
    )

    # split_ids will now work perfectly
    split_ids = tokenized_dataset.train_test_split(test_size=0.05, seed=42)
    print("Dataset successfully split:", split_ids)



    if FINETUNE_MODE == "qlora":
        bnb_config = BitsAndBytesConfig(
            load_int_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=COMPUTE_DTYPE
        )

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto"
        )
        model.resize_token_embeddings(len(tokenizer))
        model= prepare_model_for_kbit_training(model)

    elif FINETUNE_MODE in ("lora", "full"):
        model= AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=COMPUTE_DTYPE,
            device_map= "auto"
        )
        model.resize_token_embeddings(len(tokenizer))

    if FINETUNE_MODE in ("lora", "qlora"):
        lora_config= LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules= [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj"
            ],
            modules_to_save=["embed_tokens", "lm_head"]
        )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()


    @dataclass
    class TTSDataCollator:
        pad_token_id: int

        def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
            max_len = max(len(f["input_ids"]) for f in features)
            batch_input_ids, batch_labels, batch_mask = [], [], []

            for f in features:
                pad_len = max_len - len(f["input_ids"])
                batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
                batch_labels.append(f["labels"] + [-100] * pad_len)
                # Fix the TypeError: build a list of 1s representing the sequence attention mask
                batch_mask.append([1] * len(f["input_ids"]) + [0] * pad_len)

            return {
                "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
                "attention_mask": torch.tensor(batch_mask, dtype=torch.long)
            }

    # training_args = TrainingArguments(
    #     output_dir=OUTPUT_DIR,
    #     per_device_train_batch_size= 1 if not IS_H100_OR_AMPERE else 8,
    #     gradient_accumulation_steps= 16 if not IS_H100_OR_AMPERE else 2,
    #     learning_rate=2e-4 if FINETUNE_MODE != "full" else 3e-5,
    #     num_train_epochs= 3,
    #     lr_scheduler_type="cosine",
    #     warmup_steps= int(0.05*3),
    #     logging_steps=10,
    #     eval_strategy= "steps",
    #     eval_steps= 50,
    #     save_strategy="steps",
    #     fp16=not IS_H100_OR_AMPERE,
    #     bf16=IS_H100_OR_AMPERE,
    #     gradient_checkpointing=True,
    #     optim="paged_adamw_8bit" if FINETUNE_MODE == "qlora" else "adamw_torch",
    #     report_to="none"
    # )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1 if not IS_H100_OR_AMPERE else 2,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16 if not IS_H100_OR_AMPERE else 8,
        learning_rate=2e-4 if FINETUNE_MODE != "full" else 3e-5,
        num_train_epochs=20,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # Note: int(0.05 * 3) evaluated to 0 warmup steps!
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="epoch",
        fp16=not IS_H100_OR_AMPERE,
        bf16=IS_H100_OR_AMPERE,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if FINETUNE_MODE == "qlora" else "adamw_torch",
        use_liger_kernel=True,  # Optional: requires `liger-kernel` in Modal image
        report_to="none",
    )


    trainer= Trainer(
        model= model,
        args= training_args,
        # Fix NameError: reference the correct split_ids variable created in the previous cell
        train_dataset= split_ids["train"],
        eval_dataset= split_ids['test'],
        data_collator= TTSDataCollator(pad_token_id=tokenizer.pad_token_id)
    )

    # train
    trainer.train()
    model.save_pretrained(os.path.join(OUTPUT_DIR,  "final_model"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_tokenizer"))

    # commit to volumne
    vol.commit()


@app.function(
    image= image, 
    cpu=8.0,
    memory=16*1024, 
    volumes={"/data": vol}, 
    timeout=3600
)
def run_inference():
    import torch
    import soundfile as sf
    from transformers import AutoTokenizer, AutoModelForCausalLM, EncodecModel
    from peft import PeftModel
    import warnings
    warnings.filterwarnings(action="ignore")

    MODEL_DIR = "/data/tts-qlora-checkpoints/final_model"
    TOKENIZER_DIR = "/data/tts-qlora-checkpoints/final_tokenizer"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base_model, MODEL_DIR).eval()
    codec_model = EncodecModel.from_pretrained("facebook/encodec_24khz").to(DEVICE).eval()

    AUDIO_TOKEN_OFFSET = tokenizer.convert_tokens_to_ids("<|aud_0_0|>")
    AUDIO_END_ID = tokenizer.convert_tokens_to_ids("<|audio_end|>")
    NUM_CODEBOOKS = 8
    CODEBOOK_SIZE = 1024

    @torch.no_grad()
    def synthesize(text: str, output_wav: str="/data/output.wav"):
        prompt = f"<|tts_start|>{text}<|audio_start|>"
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)

        generated = model.generate(
            input_ids,
            max_new_tokens=1600,
            do_sample=True,
            temperature=0.8,
            top_p= 0.95,
            eos_token_id=AUDIO_END_ID
        )

        new_tokens = generated[0, input_ids.shape[1]:].tolist()

        if AUDIO_END_ID in new_tokens:
            new_tokens = new_tokens[:new_tokens.index(AUDIO_END_ID)]

        # Trim to complete frames of 8 codebooks
        valid_len = (len(new_tokens) // NUM_CODEBOOKS) * NUM_CODEBOOKS
        new_tokens = new_tokens[:valid_len]

        num_frames = valid_len // NUM_CODEBOOKS
        codes = torch.zeros((1,1, NUM_CODEBOOKS, num_frames), dtype=torch.long, device=DEVICE)

        for idx, tok in enumerate(new_tokens):
            t = idx // NUM_CODEBOOKS
            cb = idx % NUM_CODEBOOKS
            code_val = max(
                0,
                min(CODEBOOK_SIZE - 1, tok - AUDIO_TOKEN_OFFSET - cb * CODEBOOK_SIZE),
            )
            codes[0, 0, cb, t] = code_val

        audio_values = codec_model.decode(codes, [None])[0]
        sf.write(output_wav, audio_values[0, 0].cpu().numpy(), 24000)
        print(f"Saved synthesize speech to {output_wav}")

    synthesize("Hello, this is a fine-tuned neural text to speech model. ")
    vol.commit()



@app.local_entrypoint()
def main(preset: str="a10g"):
    fn = finetune_tts_model.with_options(**PRESET[preset])
    # fn = run_inference.with_options(**PRESET[preset])
    fn.remote() # call remote function


