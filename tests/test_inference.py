import numpy as np
import pytest

from spark_tts.inference.audio_export import save_audio
from spark_tts.inference.token_decoder import extract_codec_ids


def test_extract_codec_ids_preserves_order_and_ignores_other_text():
    semantic, global_ids = extract_codec_ids(
        "prefix<|bicodec_global_8|><|bicodec_semantic_3|>"
        "<|bicodec_semantic_17|>tail"
    )
    assert semantic == [3, 17]
    assert global_ids == [8]


def test_extract_codec_ids_empty_when_no_codec_tokens():
    assert extract_codec_ids("plain text") == ([], [])


def test_save_audio_rejects_empty_waveform(tmp_path):
    with pytest.raises(ValueError, match="empty waveform"):
        save_audio(np.array([], dtype=np.float32), 16000, tmp_path / "empty.wav")
