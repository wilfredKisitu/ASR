"""Dataset formatting helpers."""

from collections.abc import Callable
from typing import Any

import numpy as np

from spark_tts.data.audio_tokenization import tokenize_audio_example


def make_formatting_function(
    audio_tokenizer: Any,
    audio_volume_normalize: Callable[[np.ndarray], np.ndarray],
) -> Callable[[dict[str, Any]], dict[str, str]]:
    return lambda example: tokenize_audio_example(
        example,
        audio_tokenizer,
        audio_volume_normalize,
    )
