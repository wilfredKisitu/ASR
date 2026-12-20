"""Generate speech from text using a fine-tuned Spark-TTS model."""

import logging
from typing import Any

import numpy as np
import torch

from spark_tts.core.device import get_device
from spark_tts.inference.token_decoder import extract_codec_ids

logger = logging.getLogger(__name__)


@torch.inference_mode()
def generate_speech_from_text(
    text: str,
    model: Any,
    tokenizer: Any,
    audio_tokenizer: Any,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 1.0,
    max_new_audio_tokens: int = 2048,
) -> np.ndarray:
    device = get_device()
    prompt = (
        "<|task_tts|><|start_content|>"
        + text
        + "<|end_content|><|start_global_token|>"
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_audio_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = generated[:, inputs.input_ids.shape[1]:]
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=False)[0]
    semantic_ids, global_ids = extract_codec_ids(decoded)
    if not semantic_ids:
        logger.warning("No semantic BiCodec tokens were generated.")
        return np.array([], dtype=np.float32)

    semantic_tensor = torch.tensor(semantic_ids, dtype=torch.long).unsqueeze(0)
    global_tensor = (
        torch.tensor(global_ids, dtype=torch.long).unsqueeze(0)
        if global_ids
        else torch.zeros((1, 1), dtype=torch.long)
    )
    audio_tokenizer.device = device
    audio_tokenizer.model.to(device)
    waveform = audio_tokenizer.detokenize(global_tensor.to(device), semantic_tensor.to(device))
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().cpu().numpy()
    return np.asarray(waveform, dtype=np.float32).squeeze()
