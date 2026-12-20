"""Load the Spark-TTS BiCodec tokenizer."""

import logging
from pathlib import Path
from typing import Any

from spark_tts.core.device import get_device

logger = logging.getLogger(__name__)


def load_bicodec(model_dir: Path) -> tuple[Any, Any]:
    from sparktts.models.audio_tokenizer import BiCodecTokenizer
    from sparktts.utils.audio import audio_volume_normalize

    device = str(get_device())
    logger.info("Loading Spark-TTS BiCodec tokenizer on %s", device)
    return BiCodecTokenizer(str(model_dir), device), audio_volume_normalize
