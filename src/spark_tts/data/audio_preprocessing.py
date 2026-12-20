"""Audio normalization and resampling."""

from collections.abc import Callable

import numpy as np
import torch
import torchaudio.transforms as transforms


def preprocess_audio(
    audio: np.ndarray,
    sampling_rate: int,
    target_sampling_rate: int,
    volume_normalize: bool,
    normalize: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sampling_rate <= 0 or target_sampling_rate <= 0:
        raise ValueError("Sampling rates must be positive.")
    if sampling_rate != target_sampling_rate:
        resampler = transforms.Resample(
            orig_freq=sampling_rate,
            new_freq=target_sampling_rate,
        )
        audio = resampler(torch.from_numpy(audio)).numpy()
    if volume_normalize:
        audio = normalize(audio)
    return np.asarray(audio, dtype=np.float32)
