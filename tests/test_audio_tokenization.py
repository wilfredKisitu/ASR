import numpy as np
import torch

from spark_tts.data.audio_tokenization import tokenize_audio_example


def test_tokenize_audio_example_formats_semantic_and_global_ids(monkeypatch):
    class FakeCodecModel:
        def tokenize(self, batch):
            assert set(batch) == {"wav", "ref_wav", "feat"}
            return torch.tensor([[2, 4]]), torch.tensor([[9]])

    class FakeAudioTokenizer:
        config = {"sample_rate": 16000, "volume_normalize": False}
        device = torch.device("cpu")
        model = FakeCodecModel()

        @staticmethod
        def get_ref_clip(audio):
            return audio[:2]

    monkeypatch.setattr(
        "spark_tts.data.audio_tokenization.extract_wav2vec2_features",
        lambda audio, tokenizer: torch.zeros((1, 1, 1)),
    )
    result = tokenize_audio_example(
        {
            "source": "speaker-1",
            "text": "hello",
            "audio": {
                "array": np.array([0.1, 0.2, 0.3], dtype=np.float32),
                "sampling_rate": 16000,
            },
        },
        FakeAudioTokenizer(),
        lambda audio: audio,
    )
    assert result["text"] == (
        "<|task_tts|><|start_content|>speaker-1: hello<|end_content|>"
        "<|start_global_token|><|bicodec_global_9|><|end_global_token|>"
        "<|start_semantic_token|><|bicodec_semantic_2|>"
        "<|bicodec_semantic_4|><|end_semantic_token|><|im_end|>"
    )
