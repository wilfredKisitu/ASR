"""Convert raw audio into Spark-TTS BiCodec token sequences."""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from spark_tts.data.audio_preprocessing import preprocess_audio
from spark_tts.data.feature_extraction import extract_wav2vec2_features
from spark_tts.utils.memory import clear_cuda_cache


def tokenize_audio_example(
    example: dict[str, Any],
    audio_tokenizer: Any,
    audio_volume_normalize: Callable[[np.ndarray], np.ndarray],
) -> dict[str, str]:
    text = (
        f"{example['source']}: {example['text']}"
        if example.get("source") is not None
        else str(example["text"])
    )
    audio = example["audio"]
    config = audio_tokenizer.config
    audio_array = preprocess_audio(
        audio["array"],
        int(audio["sampling_rate"]),
        int(config["sample_rate"]),
        bool(config.get("volume_normalize", False)),
        audio_volume_normalize,
    )
    ref_wav = audio_tokenizer.get_ref_clip(audio_array)
    device = audio_tokenizer.device
    audio_tensor = torch.from_numpy(audio_array).unsqueeze(0).to(device)
    ref_wav_tensor = torch.from_numpy(np.asarray(ref_wav)).unsqueeze(0).float().to(device)

    try:
        with torch.inference_mode():
            features = extract_wav2vec2_features(audio_tensor, audio_tokenizer)
            semantic_ids, global_ids = audio_tokenizer.model.tokenize(
                {
                    "wav": audio_tensor,
                    "ref_wav": ref_wav_tensor,
                    "feat": features.to(device),
                }
            )
        semantic_tokens = "".join(
            f"<|bicodec_semantic_{int(token)}|>"
            for token in semantic_ids.detach().cpu().reshape(-1).tolist()
        )
        global_tokens = "".join(
            f"<|bicodec_global_{int(token)}|>"
            for token in global_ids.detach().cpu().reshape(-1).tolist()
        )
    finally:
        del audio_tensor, ref_wav_tensor
        clear_cuda_cache()

    sequence = "".join(
        (
            "<|task_tts|>",
            "<|start_content|>", text, "<|end_content|>",
            "<|start_global_token|>", global_tokens, "<|end_global_token|>",
            "<|start_semantic_token|>", semantic_tokens, "<|end_semantic_token|>",
            "<|im_end|>",
        )
    )
    return {"text": sequence}
